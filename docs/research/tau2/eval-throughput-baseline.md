# 经验卡：Qwen3-4B 纯评测吞吐基线（2026-11-18）

一次性的吞吐测量，用来回答「现有 AiLab H200 worker 上，4B 模型跑纯推理评测能有多快」。 留作以后排期和选并发的参考基线，不是推荐配置——测量用了
FP8，真实评测和训练**必须**用权重原生精度。

## 1 环境

| 项     | 值                                                                          |
| ------ | --------------------------------------------------------------------------- |
| 日期   | 2026-11-18                                                                  |
| worker | `gpu-lg-cmc-h-h200-1745`，H200                                              |
| GPU    | **4 张**（`GPUS=0,1,2,3` → `dp_size=4`、`tp_size=1`，每卡一个独立 replica） |
| 模型   | `Qwen3-4B-Instruct-2507`（dense，36 层，262144 context）                    |
| SGLang | zjy 的共享 runtime（`/root/phai-data/zjy/sglang-qwen38/venv`），只读复用    |

## 2 怎么起的

不走 AReaL 的 `SGLangConfig`，走 `$D/sglang-qwen38-serve/` 这套独立 serving stack：

```bash
PROFILE=qwen3-4b   # bin/profiles/qwen3-4b.env
$D/sglang-qwen38-serve/bin/serve.sh start qwen3-4b
```

展开后的实际命令（从活着的 server 日志的 `server_args` 读出）：

```bash
python -m sglang.launch_server \
  --model-path $D/models/Qwen3-4B-Instruct-2507 \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
  --host 127.0.0.1 --port 30001 \
  --tp-size 1 --dp-size 4 --context-length 262144 \
  --tool-call-parser qwen \
  --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --quantization fp8 \
  --mem-fraction-static 0.90 --max-running-requests 256 --cuda-graph-max-bs-decode 256
```

关键点：

- **radix cache 开着**（没传 `--disable-radix-cache`，SGLang 默认即开）。 日志确认
  `'disable_radix_cache': False`、`Init Unified Radix Cache`。
- `max_total_num_tokens = 1,760,260`（每 replica 的 KV 容量）。
- `--max-running-requests 256` 和 `--cuda-graph-max-bs-decode 256` 成对设置， 让满载 batch 仍留在
  cuda graph 路径上。
- gateway 在 `23001`，SGLang 在 `30001`；评测只打 gateway，不接任何外部 API。

## 3 吞吐（`sglang.bench_serving`，IN=1024 / OUT=512）

| profile              | 并发 | 输出 tok/s | 总 tok/s | TTFT   | TPOT    |
| -------------------- | ---- | ---------- | -------- | ------ | ------- |
| qwen3-4b fp8         | 1    | 319        | 956      | 34 ms  | 3.07 ms |
| qwen3-4b fp8         | 16   | 4,146      | 12,438   | 105 ms | 3.62 ms |
| qwen3-4b fp8         | 64   | 13,533     | 40,599   | 97 ms  | 4.37 ms |
| qwen3-4b fp8         | 128  | 22,621     | 67,862   | 314 ms | 5.00 ms |
| qwen3-4b fp8         | 256  | 27,000     | 81,000   | 769 ms | 7.85 ms |
| qwen3-4b **bf16**    | 256  | 27,265     | 81,795   | 731 ms | 7.93 ms |
| qwen3.5-4b fp8 + MTP | 256  | 31,547     | 94,642   | 332 ms | 7.01 ms |

读法：

- **c256 上 fp8 和 bf16 没有差别**（27,000 vs 27,265，在噪声内）。该并发下瓶颈已不是权重带宽， 所以用原生 bf16
  精度不损失吞吐。FP8 的收益只在低并发区。
- 并发从 64 升到 256，吞吐翻一倍，代价是 TTFT 从 97 ms 涨到 769 ms。评测不在意 TTFT，选 256。
- MTP 那一档（+17% 吞吐，TTFT 减半）**用不上**：Qwen3-4B-Instruct-2507 的 config 里没有 `mtp_*`， 没有 MTP
  层。只有 Qwen3.5-4B 能用。

## 4 这一轮评测跑了多少、花了多久

两个 benchmark 并行，一个 server 同时服务 agent、user simulator、NL judge、噪声生成和偏差审计。

| benchmark       | 内容                                                                   | 并发                  |
| --------------- | ---------------------------------------------------------------------- | --------------------- |
| τ²-bench        | airline(全部) + retail(全部) + telecom(2285 池里的前 114)，各 4 trials | 64                    |
| AgentNoiseBench | 12 个噪声条件 × 3 domain × 15 任务 × 1 trial                           | 每条件 15，8 条件并行 |

产出 τ² 每 domain 200 条 simulation，NoiseBench 共 394 条。

**总墙钟 3181 s ≈ 53 分钟。** 分项：

| 作业                                             | 耗时     |
| ------------------------------------------------ | -------- |
| τ² airline                                       | 488 s    |
| τ² retail                                        | 1027 s   |
| τ² telecom(114)                                  | 1167 s   |
| NoiseBench 最慢的一条（airline/user_redundancy） | 3123 s   |
| NoiseBench 多数条件                              | 30–140 s |

尾部由极少数条件主导：`airline/user_redundancy`、`retail/tool_induce`（1955 s）、
`telecom/tool_incomplete`（1819 s）三条几乎吃掉了全部墙钟，其余都在两分钟内结束。 排期按尾部算，不按均值算。

## 5 已知缺口

- telecom 的 NoiseBench 没跑完：每个条件只有 2–4 条（应为 15）。airline 和 retail 完整。
- FP8 是测量配置，不是评测配置。正式评测和训练一律用权重原生精度；本卡的数字因此是上界， 但由第 3 节可知在 c256 上这个上界和 bf16 基本重合。

## 6 可以搬进 AReaL 的部分

`SGLangConfig` 已有字段，改 yaml 即可（`areal/api/cli_args.py`）：

```yaml
sglang:
  disable_radix_cache: false   # 默认 true，关着前缀复用，KV 池白分配
  max_running_requests: 256    # 默认 None，SGLang 自算的值对 4B 偏低
  cuda_graph_max_bs: 256       # 默认 None，大 batch 会掉出 cuda graph
  mem_fraction_static: 0.90    # 已经一致
```

`scripts/tau2/checkpoint_eval.py:398` 已经单独 override 了
`sglang.disable_radix_cache=false`， 其余三项还没有。`chunked_prefill_size` 在 AReaL 里默认
`-1`（为训练精度刻意禁用）， 纯评测可以开，但要按 profile 分开设，不能一刀切。

不要搬：`--quantization fp8`、`--kv-cache-dtype fp8_e4m3`、speculative/MTP。前两个改精度， 第三个 4B 模型没有
MTP 层。

## 7 原始材料

- 运行目录：`$D/eval-runs/20261118-qwen3-4b-bench-eval/`
  （`timings.tsv`、`eval.out`、`bench/*.out`、`bin/`）
- serving
  stack：`$D/sglang-qwen38-serve/bin/`（`serve.env`、`launch.sh`、`profiles/qwen3-4b.env`）
- server 日志：`$D/sglang-qwen38-serve/run/gpu-lg-cmc-h-h200-1745/qwen3-4b/sglang.log`
