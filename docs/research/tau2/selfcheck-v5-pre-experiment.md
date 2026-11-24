# self-check v5 提示词离线预实验（2026-11-24，进行中）

离线预实验第二轮，对象是 **5.0 提示词**：它把 4.x 的 certainty / verifiability / effect 三元组和 Q
表换成一个二元问题——用户有没有偏离剧本——外加定位到 用户轮次上的分类错误（`incorrect_info` / `out_of_scope` /
`failed_to_answer` / `premature_stop`）， $\omega_i \in \{0, 1\}$。

和 4.x
那轮（[selfcheck-prompt-pre-experiment.md](selfcheck-prompt-pre-experiment.md)）的区别不只是提示词：

- **轨迹源换了。** 4.x 那轮打的是 2026-11-18 存盘的 AgentNoiseBench 轨迹（人工注入噪声的 12 个条件）。 这轮打的是
  `scripts/tau2/evaluate.py` 在官方 100 题 test set 上现跑的轨迹，噪声来自**用户模拟器本身的 强弱**，而不是注入。
- **用户模拟器是自变量。** 三档：Qwen3-4B-Instruct-2507（弱）、Qwen3.5-4B（中，与 actor 同模型）、
  deepseek-flash（强）。每档 100 题 × 20 trial = 2000 条。
- **两个打分模型**，和 4.x 那轮一样：Qwen3.8-27B-FP8 与 Qwen3.5-4B。

实现在 `areal/selfcheck/{prompt,schema,scoring}.py`（提示词与解析）和
`scripts/tau2/selfcheck_offline.py`（`--areal-run` + `--prompt-version 5.0`）。

> **结论还没有。** 本文件现在只记设置和启动时踩到的环境问题；数字等轨迹和打分跑完再补。

## 1 设置

| 项                       | 值                                                                                           |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| pod                      | `ws-f7d3b33ab4592aac-worker-wzl5j`，host `gpu-l-lg-cmc-h-h200-0111`，8 × H200                |
| actor（被评测的 policy） | `$D/models/Qwen3.5-4B`，GPU 4-7 上已有的 SGLang 服务，内部口 `:30002`                        |
| 弱用户                   | `Qwen/Qwen3-4B-Instruct-2507`，GPU 2-3，`:30001`                                             |
| 强用户                   | `deepseek-flash`，官方 API（**未启动**，见第 3 节）                                          |
| 打分模型                 | `Qwen/Qwen3.8-27B-FP8`（GPU 0-1，`:30000`）与 `Qwen/Qwen3.5-4B`（`:30002`）                  |
| 任务集                   | `--task-set test`，`domains=[airline,retail,telecom]` = 官方 20/40/40 = 100 题               |
| trial 数                 | 20，即每档 2000 episode                                                                      |
| 采样温度                 | **1.0**，不是 `evaluate.py` 的默认 0（见下）                                                 |
| episode 并发             | `evaluation_rollout.max_concurrent_rollouts=256`                                             |
| 产物                     | `$D/selfcheck-v5-runs/{user-3-4b,user-3.5-4b}/`，打分结果在 `scored/<corpus>-by-<scorer>/`   |
| 启动脚本                 | `$D/.scratch/v5-eval-run.sh`、`v5-user-3-4b.sh`、`v5-user-35-4b.sh`、`v5-selfcheck-score.sh` |

### 为什么温度是 1.0

`evaluate.py --temperature` 默认 0，为的是 checkpoint 之间分数可比。但 T=0 是贪心解码，同一题的 20 个 trial
会是同一条轨迹的 20 份拷贝，语料里只剩 ~100 条不同的 episode。T=1.0 同时也是 self-check 在训练里
真正面对的分布（`config_grpo.yaml` 的 `gconfig.temperature: 1.0`；`eval_gconfig` 的 0.0 只服务于
checkpoint 打分）。

### 为什么基础配置是 `config_grpo.yaml` 而不是 ablation 配置

`config_selfcheck_ablation.yaml` 是 `algorithm: ppo`，而 `validate_ppo_contract`
（`examples/tau2/train.py:468`）要求 `eval_gconfig.temperature == 0`；`load_eval_config` 正是把
`--temperature` 写进这个字段，所以 PPO 系的配置跑不了 T=1 的语料。改成 `config_grpo.yaml`——2026-11 那批重复评测用的就是它
（`docs/research/tau2/scripts/qwen3-2507/launch_eval.sh`）——并把 ablation 实际生成 episode 用的几项
显式覆盖回来：`econfig.benchmark_variant=fixed`、`rollout.agent.tool_call_parser=qwen25`
（`config_grpo` 留的是 `qwen3_coder`）、用户与 judge 的 `top_p=1.0` / `max_tokens=4096`。 核对过两份
resolved config：`econfig.*`、`eval_gconfig.*`、`*.agent.*` 里只剩温度一项不同。 `sglang.*`
不在覆盖之列——这轮 attach 到别人起好的服务，本配置的任何 SGLang 参数都不会进到进程里。

## 2 启动时踩到的四个环境问题

都不是代码 bug，是这套离线评测第一次不经 `scripts/tau2/run.sh` 启动暴露出来的：`run.sh` 顺手设好的东西，
手写启动脚本得自己补。记在这里，因为 pod 是一次性的，换 pod 还会再踩。

1. **`--model-path` 必须是服务自己的 `model_path`，不能是 HF repo id。**
   `_attached_server`（`scripts/tau2/evaluate.py:618`）拿 `/get_model_info` 的 `model_path`
   和 `--model-path` 比 `Path.resolve()`，不等就拒绝，理由是 attach 放弃了"评的就是这份权重"的构造性保证。 服务报的是
   `/root/phai-data/lgx/models/Qwen3.5-4B`，所以得写这个路径，`Qwen/Qwen3.5-4B` 会被拒。
1. **cwd 必须用物理路径。** `$D` 是 GPFS 上的符号链接，`cd $D/Areal` 之后 `os.getcwd()` 返回真实路径， 而
   `PYTHONPATH` 还是符号链接路径；`parse_cli_args` 用两者之间的相对路径构造 hydra 的 config search path，不一致就拼出
   `/mnt/shared-storage-gpfs2/mnt/shared-storage-gpfs2/...` 这种不存在的目录。
   `cd -- "$D/Areal" && pwd -P` 统一成一种写法即可。
1. **必须绕开 pod 的 egress proxy。** pod 导出
   `http_proxy=httpproxy-headless...:3128`，`no_proxy` 只列了 localhost。controller 连 Guard
   用的是宿主 IP（`10.102.250.79`），于是请求被送进 proxy， proxy 到不了：日志停在
   `Guard INFO: Starting Guard on <ip>:<port>`，后面一行都没有，controller 在 `_configure_worker`
   里无限等。实测 `curl --noproxy ""` 打活着的 Guard 什么都没有， `--noproxy "*"` 返回
   404。`scripts/sao/runtime_env.sh:31` 为同一个原因设了 `NO_PROXY='*' no_proxy='*'`。
1. **rollout proxy 需要 `AREAL_ALLOW_DEFAULT_ADMIN_KEY=1`。** 它绑宿主 IP，
   `areal/infra/utils/http.py:96` 对非 loopback 绑定 + 内置 admin key 直接 `RuntimeError`。
   `run.sh:49` 和 `checkpoint_eval.py:794` 都设了这个确认位，这个 pod 上的每次运行都是这么起的。

## 3 deepseek-flash 这一档没跑

两个独立的缺口，第二个要用户给：

- **网络**：GPU worker 到不了公网，只能走开发机的 egress relay（`bin/lib.sh:28`）。实测
  `curl --proxy http://100.103.221.233:23787 https://api.deepseek.com/v1/models` 返回
  **401**—— 路由是通的，缺的只是凭据。
- **凭据**：`$D` 下任何 env 文件里都没有 `DEEPSEEK_API_KEY`
  （`selfcheck-ablation-env.sh`、`selfcheck-local-llm.env` 只有本地 SGLang 的 key），两台机器的环境变量
  里也没有。

补上 key（`run.sh` 期望的形式是 `TAU2_DEEPSEEK_ENV_FILE` 指向一个 0600 的 env 文件）之后，这一档的命令 与另两档只差
`econfig.user_llm` 三项和一个 `--proxy`。注意它花真钱：2000 episode × 每局约 20 轮用户回复。

## 4 代码改动

5.0 的提示词、schema、`compute_omega_v5` 在 11-23 就进来了（`05f1a29`），但当时没有任何入口能跑：

- `examples/tau2/selfcheck_scorer.py::_record` 只解析 4.x 记录；
- `scripts/tau2/selfcheck_offline.py` 只读 `simulations` 形态的 results 文件，而这轮的轨迹是
  `evaluate.py` 的**单次 attempt 记录**，里面只有 transcript，没有 task，因此也没有 4.3 / 5.0 需要的 用户剧本。

`9ff3a22` 补上这两处：`_record` 走 `parse_self_check_v5` + `compute_omega_v5`，并用 transcript 自己的
用户消息 id 去执行"错误必须定位在 USER 轮"这条规则；`load_areal_run` / `--areal-run` 读评测输出目录的
`trajectories/`，只保留 `completed` 的 attempt，再按 domain / split / task_id 从 tau2 registry 取回
`user_scenario`。记录里新增 `user_error` 和 `errors`，`q` / `events` / `compliance` 保留为空，这样一个
reader 能同时读两个版本的 records.jsonl；没解析成功的 5.0 记录报 `user_error: null`，不是"用户干净"。

`Tau2PPOConfig` 仍然拒绝 `selfcheck_prompt_version: 5.0`——训练里的 turn 级路径
（`compute_turn_q`）读的还是 4.x 的 events，这轮没碰它。
