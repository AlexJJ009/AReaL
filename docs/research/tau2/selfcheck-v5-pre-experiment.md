# self-check v5 提示词离线预实验（2026-11-24，进行中）

离线预实验第二轮，对象是 **5.0 提示词**：它把 4.x 的 certainty / verifiability / effect 三元组和 Q
表换成一个二元问题——用户有没有偏离剧本——外加定位到 用户轮次上的分类错误（`incorrect_info` / `out_of_scope` /
`failed_to_answer` / `premature_stop`）， $\omega_i \in \{0, 1\}$。

和 4.x
那轮（[selfcheck-prompt-pre-experiment.md](selfcheck-prompt-pre-experiment.md)）的区别不只是提示词：

- **轨迹源换了。** 4.x 那轮打的是 2026-11-18 存盘的 AgentNoiseBench 轨迹（人工注入噪声的 12 个条件）。 这轮打的是
  `scripts/tau2/evaluate.py` 在官方 100 题 test set 上现跑的轨迹，噪声来自**用户模拟器本身的 强弱**，而不是注入。
- **用户模拟器是自变量。** 三档：Qwen3-4B-Instruct-2507（弱）、Qwen3.5-4B（中，与 actor 同模型）、 CPA 火山按量
  `deepseek-v4-1-flash-261017`（强，原初设想用官方 `deepseek-flash`，2026-11-24 改走 CPA，见第 3 节）。每档初设
  100 题 × 20 trial = 2000 条（后续重整为 `official-base` 278 + `AgentNoiseBench` 540 +
  `pack1982` 1982）。
- **两个打分模型**，和 4.x 那轮一样：Qwen3.8-27B-FP8 与 Qwen3.5-4B。

实现在 `areal/selfcheck/{prompt,schema,scoring}.py`（提示词与解析）和
`scripts/tau2/selfcheck_offline.py`（`--areal-run` + `--prompt-version 5.0`）。

> **状态更新（2026-11-25）：** 本文件记录了启动排障（§2）、首次超时作废（§2.5）、DeepSeek
> 成本探针（§2.6）与初步打分（§2.7）。后续本地两档（Qwen3-4B / Qwen3.5-4B）全量语料及 case study 显示 4B
> 自检召回与精度不足、27B 外部打分存在蒸馏质疑，Self-Check 主线已停止，DeepSeek 付费队列已取消。

## 1 设置

| 项                       | 值                                                                                                   |
| ------------------------ | ---------------------------------------------------------------------------------------------------- |
| pod                      | `ws-f7d3b33ab4592aac-worker-wzl5j`，host `gpu-l-lg-cmc-h-h200-0111`，8 × H200                        |
| actor（被评测的 policy） | `$D/models/Qwen3.5-4B`，GPU 4-7 上已有的 SGLang 服务，内部口 `:30002`                                |
| 弱用户                   | `Qwen/Qwen3-4B-Instruct-2507`，GPU 2-3，`:30001`                                                     |
| 强用户                   | CPA 火山按量 `deepseek-v4.1-flash` → `deepseek-v4-1-flash-261017`（配置已通，后取消未跑，见第 3 节） |
| 打分模型                 | `Qwen/Qwen3.8-27B-FP8`（GPU 0-1，`:30000`）与 `Qwen/Qwen3.5-4B`（`:30002`）                          |
| 任务集                   | `--task-set test`，`domains=[airline,retail,telecom]` = 官方 20/40/40 = 100 题                       |
| trial 数                 | 20，即每档 2000 episode                                                                              |
| 采样温度                 | **1.0**，不是 `evaluate.py` 的默认 0（见下）                                                         |
| episode 并发             | `evaluation_rollout.max_concurrent_rollouts=96`（第一次 256，见 2.5）                                |
| episode 预算             | `eval_episode_timeout_seconds=600`（第一次留了 config_grpo 的 1800，见 2.5）                         |
| 产物                     | `$D/selfcheck-v5-runs/{user-3-4b,user-3.5-4b}/`，打分结果在 `scored/<corpus>-by-<scorer>/`           |
| 启动脚本                 | `$D/.scratch/v5-eval-run.sh`、`v5-user-3-4b.sh`、`v5-user-35-4b.sh`、`v5-selfcheck-score.sh`         |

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

## 2.5 第一次 2000 episode 整批超时作废（13:53）

**现象**：`summary.json` 写着 `status: complete`，但 2000 条里 1837 条是 infra error——其中 1646 条
`attempts: 0`，即**从来没跑过**。真正跑完的只有 283 条，而且全是 airline（行按 domain 排，还没轮到 retail 和 telecom）。

**机制**：controller 对每个 rollout task 的上限是
`evaluation_rollout.request_timeout = 3600 s`，`infra_retries` 是 3。config_grpo 把 episode
预算留在 1800 s，于是一条 straggler 最多要 3 × 1800 = 5400 s，controller 先一步把它杀了。13:53:54 所有在飞的 task
一起报 `RolloutController ERROR: Rollout timed out after 3600.0s`，剩下的行被
`record_from_unexported` 记成 infra error。`config_selfcheck_ablation.yaml` 把这个值设成 600 就是为了
这个；3 × 600 = 1800 装得进 3600。

这条是判断错的，不是没看见：启动时注意到 1800 和 ablation 的 600 不一致，但判断成"只在 straggler 上浪费 slot"，没去算它和
`request_timeout` × `infra_retries` 的乘积关系。

**顺带测出来的第二件事：并发 256 买不到吞吐，只买到排队。** 283 条完成记录铺在 22.5 分钟里 = 12.6 episode/min，即平均每条 episode
20 分钟墙钟——而这批语料的 `policy_turns` 中位数只有 10（p90 是 47，上限 100）。actor 的四张卡当时已经 54–100%
利用率，服务本身就是瓶颈，再加并发只是把每条 episode 的 墙钟推进上面那个超时里。2026-11-18 的吞吐基线在并发 64 上拿到的是 24
episode/min。现在改成 96。

## 2.6 DeepSeek 一档的真实 token 成本（4 条 airline 探针）

| 项                 | 每 episode 均值 |
| ------------------ | --------------- |
| 用户模拟器调用次数 | 12.0            |
| prompt token       | 13,982          |
| completion token   | 2,157           |

按 2000 条外推：**prompt 28.0M、completion 4.3M**。airline 是三个 domain 里最短的，retail 和 telecom
更长，所以这是下界。单价按火山按量付费的实际价目算，本文件不猜。

## 2.7 283 条残缺语料上的 v5 打分（**其中一条结论已被推翻**，见末尾）

作废那一批的 283 条 airline 轨迹，两个打分模型都打了一遍。只有一个 domain、只有弱用户一档、样本量小。

| 打分模型        | invalid rate                                         | 判 user_error       | mean ω | 错误类型分布                                                                 |
| --------------- | ---------------------------------------------------- | ------------------- | ------ | ---------------------------------------------------------------------------- |
| Qwen3.8-27B-FP8 | **0.35%**（1/283 empty_output）                      | 239/282 = **84.8%** | 0.153  | out_of_scope 689、failed_to_answer 114、premature_stop 55、incorrect_info 48 |
| Qwen3.5-4B      | 11.0%（23 request_error、5 message_id、2 tool_call） | 97/252 = 38.5%      | 0.615  | out_of_scope 68、premature_stop 40、incorrect_info 28、failed_to_answer 12   |

**站得住的两条**：

1. **4.x 那轮 27B 43% 的 `empty_output` 问题消失了**：0.35%。三件事一起变了（5.0 的 schema 更小、 xgrammar
   约束解码、`max_tokens` 16384），没有拆开归因。
1. **27B 判的比例远高于 4B**，且 `out_of_scope` 在 27B 的判词里占压倒多数（689/906）。若直接按 ω 用，
   大部分轨迹权重归零。后续在官方 base 集上仍然如此（64.7% 对 19.6%，`out_of_scope` 331）。

**已被推翻的一条**：当时记下"被判错的那批 reward 反而更高"（27B：0.082 对 0.023；3.5-4B：0.144 对
0.039），并据此怀疑和方法前提反着。**这个结论作废**：那 283 条是个退化语料，全体 reward 都在 0.02–0.14，几乎没有成功的
episode，两组之差是噪声。在官方 base 集（274 条，reward 有真实分布）上方向 是**符合**方法前提的：

| 打分模型        | 判 user_error | 被判错组 reward | 干净组 reward |
| --------------- | ------------- | --------------- | ------------- |
| Qwen3.8-27B-FP8 | 64.7%         | 0.351           | 0.653         |
| Qwen3.5-4B      | 19.6%         | 0.321           | 0.489         |

教训：在一个几乎全失败的语料上比两组 reward，比出来的差值没有意义——先看语料本身的 reward 有没有 分布，再比组间差。

至于"27B 把 agent 的轮次误判成用户的"这个怀疑（smoke 里见过判词说"用户提供了预订详情、basic-economy 状态、政策解释"，而这些是 agent
说的），仍然没有排除，要靠多档用户模拟器的对比回答。

产物：残缺那批原在 `scored-partial-283ep-20261124/`，已被后续的目录重整覆盖；官方 base 集那批在
`$D/selfcheck-v5-runs/scored/official-base-user-3-4b-by-{27b,3.5-4b}/`。

## 3 deepseek-flash 这一档：路由和凭据都已解决，还没排队

原本两个缺口，现在都没了。**用户 2026-11-24 指定走 CPA 上火山的按量付费，不走 DeepSeek 官方 API。**

- **网络**：GPU worker 到不了公网，只能走开发机的 egress relay / CPA（`bin/lib.sh:28`）。 CPA 在
  `100.103.221.233:8317`，worker 直连可达（`NO_PROXY='*'` 下不经 pod 的 egress proxy）。
- **凭据**：CPA 的 client key，抄进 `$D/.scratch/tau2-cpa.env`（0600）作 `TAU2_CPA_API_KEY`。 `$D`
  下原本没有任何 `DEEPSEEK_API_KEY`，两台机器的环境变量里也没有。
- **模型名**：请求 `deepseek-v4.1-flash`，provider 返回的 `model` 是
  **`deepseek-v4-1-flash-261017`**（模型名与 `AReaL/AGENTS.md` 一致；计费通道由用户 2026-11-24 特别批准改走
  CPA 火山按量付费，而非默认的火山 plan）。每个 episode 的 `raw_data.model` 都会记下来，provider 换模型就停。

所以这一档的命令与另两档只差三项：

```
econfig.user_llm=openai/deepseek-v4.1-flash
econfig.user_llm_base_url=http://100.103.221.233:8317/v1
econfig.user_llm_api_key_env=TAU2_CPA_API_KEY
```

NL judge **不跟着换**，三档都用本机 Qwen3-4B-Instruct-2507。本轮的自变量只有用户模拟器；judge 跟着 用户模型变，官方 reward
的测量方式就每档不同，而 2.7 那张表正是在比"被判错 / 没被判错"两组的 reward。 这也让 judge 不花钱。

启动脚本是 `$D/.scratch/v5-user-deepseek.sh`，`check-config` 已过。**还没排队**：先要本机两档跑完、 并确认 2.6
的成本可接受。

## 4 代码改动

5.0 的提示词、schema、`compute_omega_v5` 在 11-23 就进来了（`05f1a29`），但当时没有任何入口能跑：

- `examples/tau2/selfcheck_scorer.py::_record` 只解析 4.x 记录；
- `scripts/tau2/selfcheck_offline.py` 只读 `simulations` 形态的 results 文件，而这轮的轨迹是
  `evaluate.py` 的**单次 attempt 记录**，里面只有 transcript，没有 task，因此也没有 4.3 / 5.0 需要的 用户剧本。

`9ff3a22` 补上这两处：`_record` 走 `parse_self_check_v5` + `compute_omega_v5`，并用 transcript 自己的
用户消息 id 去执行"错误必须定位在 USER 轮"这条规则；`load_areal_run` / `--areal-run` 读评测输出目录的
`trajectories/`，只保留 `completed` 的 attempt，再按 domain / split / task_id 从 tau2 registry 取回
`user_scenario`。随后 `3dda89b` 补齐了 `--task-pack` 路径（`_run_task_pack` /
`_pack_user_scenarios`），直接从 `<pack_path>/<domain>/tasks.json` 取回剧本并标记
`condition=pack_name`。记录里新增 `user_error` 和 `errors`，`q` / `events` / `compliance`
保留为空，这样一个 reader 能同时读两个版本的 records.jsonl；没解析成功的 5.0 记录报 `user_error: null`，不是"用户干净"。

`Tau2PPOConfig` 仍然拒绝 `selfcheck_prompt_version: 5.0`——训练里的 turn 级路径
（`compute_turn_q`）读的还是 4.x 的 events，这轮没碰它。
