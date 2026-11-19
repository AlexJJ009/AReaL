# self-check 提示词离线预实验（2026-11-19）

第一轮离线预实验，只回答一个问题：**这版 self-check 提示词在真实轨迹上有没有区分度**。 不涉及训练，不改轨迹，用的是 2026-11-18 已经存盘的
AgentNoiseBench 轨迹。

方法和 Q 表见飞书设计文档；实现见 `areal/selfcheck/`、`scripts/tau2/selfcheck_offline.py`、
`scripts/tau2/selfcheck_report.py`。

## 1 设置

| 项                      | 值                                                                                             |
| ----------------------- | ---------------------------------------------------------------------------------------------- |
| 打分模型                | **`Qwen/Qwen3.8-27B-FP8`**（pod 上共享评测服务里唯一在跑的模型，思考模型）                     |
| 端点                    | pod 本机 `http://127.0.0.1:23000/v1`（`$D/sglang-qwen38-serve` 的 `qwen38-27b` profile）       |
| worker                  | `phai-gpu` = pod `worker-hk4w9`，host `gpu-lg-cmc-h-h200-0111`；服务与另一个评测项目共用       |
| 并发                    | 16（profile 自己的 `max_running_requests` 就是 16）                                            |
| `max_completion_tokens` | 16384                                                                                          |
| temperature             | 0.0                                                                                            |
| 轨迹                    | NoiseBench `20261118-qwen3-4b-bench-eval`，airline + retail × 6 条件 × 15 = **180 条/variant** |
| 条件                    | `clean`、`user_ambiguity`、`user_cognition`、`user_conflict`、`tool_fault`、`tool_wrong`       |
| 产物                    | `$D/selfcheck-runs/20261119-qwen38-27b/{full,lite}/{records.jsonl,summary.json,report/}`       |
| 墙钟                    | full 560 s，lite 198 s                                                                         |

**打分模型不是我们的 actor。** actor 是 Qwen3-4B-Instruct-2507（非思考模型），pod 上没有余量再起 一个 4B 服务（GPU 1-7
每张已占约 118/143 GiB）。所以这一轮测的是**提示词本身的区分度**，不是 4B 自己能不能照着它输出。

### 标签的限制

AgentNoiseBench 的 `noise_injections` 在我们这一轮里**全为 null**，噪声烘进了
`user_scenario.instructions`。 所以能用的 ground truth 只有**条目级的条件标签**：

- `user_*` 当正例——模拟用户确实不可靠；
- `clean` 当负例；
- `tool_*` 当**归因负对照**——这一轮里确实出了问题，但问题在工具不在用户。

定位精度只量到「`start_message_id` 落在不落在 user 消息上」；落在**哪一条** user 消息上要靠 case study。

## 2 结果

### 2.1 区分度

| variant  | clean | user\_\*  | tool\_\* | user − clean | user − tool |
| -------- | ----- | --------- | -------- | ------------ | ----------- |
| **full** | 0.214 | **0.395** | 0.328    | **+0.181**   | +0.068      |
| **lite** | 0.286 | 0.277     | 0.185    | **−0.009**   | +0.092      |

fire rate = 有效记录里「至少一个 `confirmed` 事件」的条目占比，一条轨迹只算一次。

- **full 有区分度，lite 没有。** lite 在 `clean` 上开火比在 `user_*` 上还略多一点。重新序列化 带 `[#n]`
  编号这件事，原本只是为了将来做 turn-level 定位，结果它是这版提示词能有区分度的前提。
- full 在 `tool_*` 上也开火 32.8%，和 `user_*` 的 39.5% 只差 6.8pp，**归因还很弱**。但要注意 `tool_*`
  条目里也确实有用户侧的糊涂话（见 2.4），所以这个负对照比设计时想的要脏。
- full 的 per-condition：`user_cognition` 0.429、`user_conflict` 0.414、`user_ambiguity`
  0.345， 和条件的"用户错得多不多"顺序一致。

### 2.2 Q 全是 1.0 —— 这版方法最重要的发现

两个 variant、180 × 2 条轨迹、**107 个 confirmed 事件，`verifiability` 全部是 `verifiable`**， 一个
`non_verifiable` 和 `unclear` 都没有。附录 Q 表里 `verifiable` 配任何 effect 都是 1.0，于是

> **mean Q = 1.0，ω ≡ 1，没有任何一条轨迹被降权。**

这不是实现 bug（Q 表按附录逐格写死，12 格全覆盖，并且做过两次变异测试）。看 `reason` 的原文就能
看出机制：模型报出来的每一条，都是**拿工具返回去对出来的矛盾**——"记录显示是 LAX-MIA 不是 SF-NY"、 "订单里没有鼠标"。按附录自己的定义，这类"agent
本来可以核实"的确就该判 `verifiable`。

也就是说：**一个只报它能从工具记录里证明的问题的检测器，结构上只能产出 `verifiable` 事件，而 `verifiable` 恰好是唯一不降权的那一行。**
这是方法层面的冲突，不是代码层面的。要让 ω 动起来， 得改附录的 Q 表或改提示词对 `verifiability` 的定义，二者都属于方法决策。

### 2.3 JSON 输出成功率和定位

没有用约束解码，第一轮就是要看裸输出的成功率。

| variant | 有效率    | 失败构成                                                           |
| ------- | --------- | ------------------------------------------------------------------ |
| full    | **0.956** | `empty_output` 5（16384 还是被思考撑爆）、`not_json` 2、`schema` 1 |
| lite    | **0.922** | `schema` 12、`not_json` 2、`empty_output` 1                        |

lite 的 12 个 `schema` 失败里：6 个直接输出裸的 events 数组（顶层不是对象）、3 个把 **JSON Schema 本身**抄回来当答案、2 个
`suspected` 配了非 `unclear` 的 effect、1 个把版本号写成 `4.0.0-lite`。 full 唯一的 schema 失败也是抄
schema。"把 schema 当实例"是一个值得单独记的失败模式。

定位（只有 full 有 id）：**63 个 confirmed 事件的 `start_message_id` 全部落在 user 消息上（100%）**，
无一越界。重新编号（`turn_idx + 1`）模型是读得到也遵守的。27% 的事件把 `end_message_id` 留空， 事件跨度中位数 8.5 条消息。

### 2.4 token 开销

| variant | prompt p50 | prompt max | completion p50 | completion p95 |
| ------- | ---------- | ---------- | -------------- | -------------- |
| full    | 5 692      | 53 947     | 4 522          | 12 071         |
| lite    | 10 407     | 58 748     | 1 721          | 3 873          |

lite 输入贵一倍（整段 episode + system + tools），但前缀可命中缓存；full 输入便宜，输出贵两倍半。 **这些 completion
数字只对思考模型成立**，4B 不思考，开销会低得多。

## 3 待定项

- 同一套提示词在 **Qwen3-4B-Instruct-2507** 上重跑：需要我们自己的 4B 服务，目前 pod 无显存余量。
- Q 表 / `verifiability` 定义的方法决策（2.2）。
- turn-level ω_it：`full` 的 id 已经证明可用，`selfcheck_weighting="turn"` 目前抛
  `NotImplementedError`。
- 在线 self-check 路径，以及"self-check 的 instruction/输出 token 不进 actor loss、GAE、token 计数"的断言。
- telecom 没进这一轮（11-18 的 telecom NoiseBench 只跑了 2-4 个 sim，样本不足）。

## 4 复现

代码在 worktree `$D/agent-wt/selfcheck-omega`（分支 `codex/selfcheck-omega`），共享 checkout
`$D/Areal` 不动。tau2 装在 `$D/Areal/.venv`，但 `lite` 不依赖它——每个 domain 的 system prompt 和 tool
schema 由 `scripts/tau2/dump_agent_context.py` 导出一次到 `$D/selfcheck/agent-context.json`，
再用 `--context-file` 读。

```bash
cd $D/agent-wt/selfcheck-omega && export PYTHONPATH=$PWD
export SELFCHECK_API_KEY=$(cat /root/phai-dev/home/.config/phai-keys/sglang-gateway.key)
$D/Areal/.venv/bin/python scripts/tau2/selfcheck_offline.py \
  --input "$D/eval-runs/20261118-qwen3-4b-bench-eval/noisebench/airline_clean.json" ... \
  --variant full --language en --model 'Qwen/Qwen3.8-27B-FP8' \
  --base-url http://127.0.0.1:23000/v1 --context-file $D/selfcheck/agent-context.json \
  --concurrency 16 --max-tokens 16384 --output-dir $D/selfcheck-runs/<run>/full
```

`--dry-run` 只构造请求、写 `prompts.jsonl`，不打模型，用来在上 GPU 前看提示词和估长度。
