# 训练与评测基础设施问题

> 来源：原 README 第 13.2（挂起）、15.6、16.14.8 节。拆分前的全文见 git 提交 b8d95027 中的
> docs/research/2026-10-09-tau2-high-baseline-audit/README.md。

## 1 proxy 的 session 容量泄漏：两条 episode 挂起 1 小时（已复现，已修复：`cefb0772`）

- **现象**：controller 的 task 611、643（`retail:59:trial3`、`retail:99:trial3`）都分到 engine rank
  3。submit 之后，它们一直没有打出 `STARTING SIMULATION`，也没有写尝试记录，直到 `request_timeout`（3600
  s）后才被拒绝。评测因此多花了约 45 分钟（总耗时 77 分钟，v1 是 31 分钟）。这两条按 infra 排除，不影响其他 episode 的分数。之前 5
  次运行都没有出现过。

- **机制**（读代码确认，`areal/experimental/openai/proxy/`）：

  1. 每个 episode 先 `grant_capacity`（容量 +1），再 `start_session`（容量 −1，新建 session
     `<task>-<idx>`）。
  1. 客户端 `_start_session` 每次请求的超时是 10 s；遇到 HTTP 429、超时等错误时无限重试。
  1. 修复前，服务端的 `start_session` 不是幂等的。如果它在客户端超时之后才执行完，第一次请求照样建出 `<task>-0`、消耗 1 个容量，但这个
     session 没人使用；客户端的重试又建出 `<task>-1`，再消耗 1 个容量。
  1. 每发生一次，这个 proxy 就永久少 1 个容量。`_cleanup_stale_sessions` 在 3600 s 后会删掉孤儿
     session，但不会归还容量。这个 proxy 上最后到达的 episode 因此一直拿到 429，只能等 controller 的
     `request_timeout`。

- **与本次运行的日志吻合**：rank 3 的 task 267（`retail:1`）和 275（`retail:93`）都正常完成，但 proxy 在 11:11:23
  把 `267-0`、`275-0` 当作 stale session 删除。正常完成却留下 `-0`，说明它们实际用的是 `-1`，也就是各发生了一次泄漏。泄漏 2
  次，挂起也正好 2 条。11:11:23 往前推 3600 s 是 10:11 左右，那时 rank 3 正有 34–35 个 episode 并发。

- **修复**：

  1. **`start_session` 幂等**（根治）：客户端每次 start 生成一个 `request_id`，所有重试都带同一个 id。服务端见到已处理过的
     id，就返回当时建的 session，不再消耗容量；如果那个 session 已经结束，返回 409。记录的 id 随 stale 清理一起过期。
  1. **重试打日志**：start 的每次重试都记 WARNING，拿不到容量时不再无声地等到超时。
  1. **`export_trajectories` 移到线程里执行**：构造和序列化 token 张量是 CPU 计算，原来直接在 async handler
     里跑，会阻塞事件循环，让同时到达的 start 超过 10 s 的客户端超时。这是诱因的候选之一，移走后它不再能阻塞别的请求。

  - **没有采用**"删除 stale session 时归还容量"：episode 在 start 之后崩溃时，这样会多发容量。幂等修好之后，grant 与 start
    已经一一对应，不需要这个兜底。

- **验证**：

  - 复现脚本 `scripts/official-runner/repro_proxy_capacity_leak.py` 用真实的 proxy server
    和客户端代码，在 episode A 的 `start_session` 执行期间持有 session 锁 12 s。
    - 修复前的提交 `49dadd88`：A 用的是 `A-1`，`A-0` 成了孤儿，后到的 episode B 等 40 s 仍收到 429，输出
      REPRODUCED；
    - 修复后：客户端超时重试一次，拿回 `A-0`，B 立即启动，容量回到 0，输出 NOT REPRODUCED。
  - `tests/experimental/openai/test_proxy_rollout_server.py` 新增 6 个测试。分别去掉服务端去重、客户端
    `request_id`、`to_thread`，都有对应测试失败。
  - proxy server 与 gateway 测试 50 个、tau2 测试 176 个全部通过。`test_proxy_integration.py` 需要 GPU
    和 SGLang，没有运行。

- **没有确认的**：实际运行中是什么让 `start_session` 超过 10 s 才执行完，没有访问日志能证明。候选是同步 handler 在线程池里排队或等
  `_lock`，以及上面的 export 阻塞事件循环。幂等修复不依赖诱因是哪一个。

- **与 `2d7d342a` 无关**：涉及的文件在那次提交里没有改动，这条路径也不经过组内成员丢失的处理。

## 2 Qwen3 的加速配置核查

Qwen3.5-4B 是 24 层 Gated DeltaNet 加 8 层 full attention；Qwen3-4B 是 36 层全部 full attention。

**推理（SGLang）：**

| 配置                                         | Qwen3 上                                 | 说明                                         |
| -------------------------------------------- | ---------------------------------------- | -------------------------------------------- |
| `attention_backend: flashinfer` + CUDA graph | 可用                                     | 本次评测就在用；FA3 只支持 Hopper            |
| FLA / causal-conv1d                          | 不使用                                   | 只服务于线性注意力层，装着也不影响           |
| KV cache 容量                                | 每卡 37.4 万 token，Qwen3.5 是 155 万    | `mem_fraction_static=0.75` 时实测，小 4.2 倍 |
| `disable_radix_cache: true`                  | 训练 rollout 保持关闭；eval 卡可单独打开 | 见下文 radix 一节                            |

- 评测时每个 SGLang 实例只有 4–10 条请求在跑，`num_retracted_reqs = 0`，瓶颈在 DeepSeek 用户的响应延迟。
- 训练 rollout 时每个实例 64 条并发、上下文也更长，要关注 `num_retracted_reqs`，必要时调高 `mem_fraction_static`。

**Actor update（4 卡 FSDP，用 `actor_probe.py` 跑 3 步）：** 合成数据每卡 8 条序列、长 6K–16K token，每 4
条共享一段 3K token 的前缀。

| 变体                                           | 能否启动                 | token/s | 峰值显存 | 说明                                                                            |
| ---------------------------------------------- | ------------------------ | ------- | -------- | ------------------------------------------------------------------------------- |
| **现有配置**：FSDP + FA2 + grad ckpt + packing | 是                       | 13,435  | 39.7 GB  | "每个 microbatch 只放一条序列"的规则只对 `qwen3_5` 生效，Qwen3 自动恢复 packing |
| Qwen3.5 现有配置（对照）                       | 是                       | 16,106  | 36.3 GB  |                                                                                 |
| Ulysses SP=2                                   | 是                       | 12,258  | 28.2 GB  | 32K 以内用不上                                                                  |
| Tree training                                  | 需 `pad_to_maximum=True` | 7,249   | 54.5 GB  | padding 的开销大于共享前缀省下的计算                                            |
| Archon，默认 selective AC                      | 否，OOM                  | —       | —        |                                                                                 |
| Archon，`ac_mode=full`                         | 是                       | 12,980  | 37.6 GB  |                                                                                 |
| Archon，`ac_mode=full` + compile               | 是                       | 13,368  | 39.5 GB  |                                                                                 |

- **结论：沿用现有 FSDP 配置，不再加其他优化。**
- 在这个长度区间，Qwen3 每 token 比 Qwen3.5 慢约 17%，原因是 36 层 full attention 的计算量。
- **没有测的：**
  - FP8：A100 不支持。
  - Qwen3 的 critic 路径：`Qwen35TokenCriticForCausalBackbone` 只适用于 Qwen3.5，Qwen3 会走通用路径。用
    SAO 之前要单独验证。

## 3 SAO 推权重崩溃：原因与修复（2026-10-14）

**结论**：SAO 训练时把新权重传给推理服务会崩溃，原因是推理服务意外继承了训练端的显存管理工具。修复后 SAO smoke（526）2
步都正常推送了权重，可以开始正式训练。

### 现象和影响

SAO 每训练一步 actor，就要把新的权重从训练用的 GPU（0–3）传给负责生成 rollout 的推理服务 SGLang（GPU 4–7），否则下一步采样用的还是旧
policy。传的方式叫 xccl：训练端和推理端组成一个通信组，用 NCCL 在 GPU 之间直接广播。

在 Qwen3.5-4B 上，每次传权重都会让 SGLang 崩溃，报 `illegal memory access`（访问了非法的显存地址）。9 月 27 日的 SAO
运行和 10 月 14 日 critic 的 resume（506）都是这样。不修，SAO 一步都跑不完。

### 原因

训练端为了省显存，用了一个叫 torch_memory_saver（TMS）的工具：它在进程启动时被"预加载"进去，接管这个进程里所有的显存申请，方便训练间隙把显存腾出来。

AReaL 启动 SGLang 时，把训练端的环境变量原样传了过去，其中就有"预加载 TMS"这一项。结果是 SGLang 的配置里写着不用这个工具，实际上它的显存申请全被
TMS 接管了。NCCL 往这种被接管的显存里写数据时出错。

### 怎么确认的

Codex 在 8 张卡上照生产环境搭了一个只推权重、不跑对话的复现，每次只改一个条件：

| 布局                                     | SGLang 是否继承了 TMS | 结果                                                      |
| ---------------------------------------- | --------------------- | --------------------------------------------------------- |
| 1 个训练进程 + 1 个 SGLang               | 否                    | 正常                                                      |
| 4 个训练进程 + 4 个 SGLang（和生产一样） | 否                    | 正常                                                      |
| 4 + 4                                    | 是                    | 崩溃，报错和生产环境完全一样                              |
| 4 + 4，加上修复                          | 是，但启动前被清掉    | 正常；4 台 SGLang 上 627 个参数逐个核对，和训练端完全一致 |

只改"是否继承 TMS"这一个条件，就能让崩溃出现和消失，所以它就是原因。

### 修复

启动 SGLang 之前，把环境里 TMS 相关的变量去掉，其他不动（`d8f72c51`）。Codex 写的初版把这些变量名在 SGLang 的代码里又写了一遍；review
时挪到了注入它们的同一个文件（`areal/utils/offload.py`），以后改名只需改一处。新增的测试在旧代码上失败、修复后通过。

### 实际训练里的验证

SAO smoke 526 用修复后的代码跑了 2 步，两次推权重都成功，各用 1.5–2.3 秒；第 2 步评测 pass^1：总体 0.725，Airline
0.525，Retail 0.825。

### 顺带的两件事

- **`A_log` 精度**（`6bf1d96e`）：Qwen3.5 有一组参数 `A_log`，SGLang 用高精度（fp32）存，而 AReaL
  传之前统一转成了低精度（bf16），训练端对它的微小更新传过去就被舍掉了。复现实验里推完权重核对，正好是这 24 个参数对不上。现在这组参数按 fp32 传。
- **500 的 OOM**：当时 SGLang 报错的位置也在 TMS 里，很可能是同一个原因，但没有复现，未证实。

## 3 Radix（前缀）缓存：只给 dedicated eval 打开（2026-10-20，pueue 656）

- 到 649 为止，所有 PPO run 的训练 rollout 和 eval 都关着 radix（AReaL 默认
  `disable_radix_cache: true`）。多轮对话每轮都要重算整段历史（约 9k token）的 prefill；rollout 在并发 24
  左右就饱和，可能与此有关，尚未测量。
- 换权重时缓存会被清掉：SGLang 的 `update_weights_from_disk/distributed/tensor` 请求里 `flush_cache`
  默认为 `True`，AReaL 不覆盖这个默认值。
- 新开关 `eval_enable_radix_cache=true`（`examples/tau2/utils.py`，默认关闭）只对 dedicated eval
  server 打开 radix，训练 rollout 保持关闭（commit 2e8a2228，Codex 实现、Claude review；测试
  `tests/test_tau2_eval_radix.py` 先红后绿）。独立的 checkpoint 评测直接传
  `sglang.disable_radix_cache=false`。
- Qwen 用户 server（`sglang.launch_server` 直接启动）本来就开着 radix；它的权重不更新，没有风险。
- 收益未测：回放
  benchmark（`_artifacts/AReaL/codex-sao-math/tau2-eval-radix-20261020/run-bench.sh`，60 个
  episode、738 轮，不调用 API） 等有空闲 GPU 时跑。2×2 里四个 run 的 radix 设置要一致，run 3 不打开。
- 事故：656 检查独立评测的 override 时调用了 `load_expr_config`，它把解析后的配置写回了 649 run 目录的
  `config.yaml`（把 radix 改成 false， 多出一个新字段）。Claude 已恢复原值，被改写的版本留在 656 任务目录
  `overwritten-649-config.yaml`。以后的 brief 要求先把配置复制到任务目录再加载。

## 4 Qwen 用户服务器与 eval 共卡时崩溃；训练改为离线评测（2026-10-21，pueue 670–672）

- **现象**：run 3 第一次启动（670）17 分钟后，GPU 7 上的 Qwen3.5-4B 用户 SGLang 服务报
  `CUDA error: an illegal memory access`（`process_batch_result_decode`），进程退出，之后所有
  episode 连不上用户而被 rejected。670 已停，没有完成任何一步。
- **可能原因（未确证）**：用户服务器与 dedicated eval 共用 GPU 7，只有 `--mem-fraction-static 0.15`，KV 池
  54,736 token，崩溃前占用 0.86。10-18 的自部署用户重跑在独占卡上用 0.75，跑完 3,360 条没有出错。
- **处理（用户决定）**：用户服务器独占 GPU 7（`USER_MEM` 默认 0.75，KV 池 868,601 token），并在
  `tau2-ppo-qwenuser-20261021/launch_ppo_qwenuser.sh` 里加了崩溃后 5 秒自动重启；rollout 保持 GPU
  4–6。训练期不再做在线评测： Codex 671 加了默认关闭的 `offline_eval_only`（`a7dd717d`），打开后不创建 dedicated
  eval，照常每 10 步和最后一步保存 actor 与 critic 的 HF checkpoint；离线评测入口
  `scripts/tau2/evaluate.py --task-set ppo`（`e77c6350`）用同一 100 题、4 次、T=0。 测试先红（13
  failed）后绿（130 passed）。Claude 复核了 A 的代码改动。
- **run 3（672，`run3-std-beta1-v2`）**：代码快照 `src-a7dd717d`；训练题 Airline 417（含 668 救回的 7
  题，pack `tau2-areal-airline-recovered-pack-20261021-v1`）、Retail 337、Telecom
  329（`tau2-official-telecom-pack-20261021-v2`）， 每 epoch 9 步，14 epoch 共 126 步；参数在
  `run3-formal-overrides-v3.txt`。run 2 用同一快照和参数，加 `+critic_user_scenario=true`。 上面第 3 节的
  eval radix 开关在离线评测模式下不起作用。

## 5 用户工具调用没有解析；run 3 重启为 673，并排好离线评测和 method run（2026-10-21）

- **672 的 Telecom 不可用**：用户 SGLang 没开 tool-call parser，Qwen3.5 输出的
  `<tool_call><function=...>` XML 全部留在文本里（874 次，解析 0 次），用户侧工具从未执行，54 条 Telecom 里 36 条撞
  200 条消息上限，约 30 分钟一步。 672 已停。修复：`launch_ppo_qwenuser.sh` 给用户服务器加
  `--tool-call-parser qwen3_coder`（SGLang 自带）。另修了 `pueue kill` 后用户服务器残留：`setsid` 可能
  fork，改为由重启循环自己写 `user-server.pgid`。
- **run 3 = 673（`run3-std-beta1-v3`）**：快照和参数同第 4 节。前 3 步：accepted 460、rejected
  0、RateLimit 0、用户服务器重启 0，约 10.6 分钟一步；用户工具调用解析 4,466 次，文本残留 0。监控脚本
  `tau2-ppo-qwenuser-20261021/run_status.sh`（只读日志和轨迹，不调 API）。
- **Telecom 仍有约 45% 撞 200 条上限，但原因不同**：前 3 步 111 条 Telecom 里 50 条
  `stop_reason=max_steps`、全部 0 分，比例从第一批起就稳定，没有随训练上升。抽查尾部：用户模拟器在长对话里把自己当客服（"你的 MMS 已经修好了，
  我们做了 1. 关闭飞行模式……"），反复重复同一段且不发 STOP；agent 跟着输出 `{"error": "None"}` 之类的文本。51 条里只有 10 条有
  agent 把工具调用写成裸 JSON。这是 Qwen3.5-4B 用户自身的错误（角色反转 + 不终止），Airline 和 Retail 基本没有（各 1 条）。它让
  Telecom 的失败信号里有很大一部分来自用户，正是 M1/M2 要处理的情形；run 3 不停。
- **M2 实现（Codex 674，`c281a20b`）**：默认关闭的 `user_reliability_weight`。在 fresh critic forward
  之后读终止用户 边界（`user_boundary_types==3`）的 $U$，记录 $X=R-U$；每个 epoch 开始时只用之前 epoch 的记录算
  $w_u=\tau_d/(\tau_d+\hat\sigma_u^2)$（$k=2$ 收缩，domain 内归一化到均值 1，前两轮 $w=1$），冻结整轮；乘在
  whitening 之后的 actor advantage 上，critic 不变，padding 为 0。历史随 recover checkpoint
  保存，每轮权重表写到 `<log dir>/user-reliability/epoch-XXXX.jsonl`。27 个新测试和 425 个回归测试通过，与
  `analyze_noise.py` 的离线 估计逐项一致。Claude 复核：已知偏差是上一轮最后一批若在新一轮开始后才观测，会记到新一轮，晚一轮生效，仍只用过去数据。
- **离线评测 runner（Codex 675，cherry-pick 为
  `d9f6ebde`）**：`scripts/tau2/checkpoint_eval.py`。GPU 7 跑一个共享 用户服务器（与训练相同的 parser 和 0.75
  显存），GPU 0–6 各跑一个 `evaluate.py --task-set ppo`（100 题 × 4、T=0、 policy parser
  `qwen25`），默认 step 0、10…120、126；step $N$ 对应
  `epoch{(N-1)//9}epochstep{(N-1)%9}globalstep{N-1}`。judge 为火山 plan
  `deepseek-v4-1-flash-261017`（key `ark-plan-20261020.env`），每个 evaluator 并发 1。完成判据是 400
  条全部记账且凭据 hash 匹配，可断点续跑。169 测试通过。
- **gpu8 队列（顺序执行）**：代码快照 `tau2-ppo-qwenuser-20261021/src-d9f6ebde`（含 M2 和 runner）。
  - 673 run 3（快照 `src-a7dd717d`）。
  - 676 `eval-run3-std-beta1-v3`：上面的 runner，输出
    `run3-std-beta1-v3/offline-checkpoint-eval/`；dry-run 已通过。
  - 677 `method-m2-priv-beta1`：run 3 参数加
    `++critic_user_scenario=true critic.mb_spec.max_tokens_per_mb=36864 ++user_reliability_weight=true`，β=1（`method-m2-priv-overrides-v2.txt`）。新快照的
    `config_ppo.yaml` 已有 `offline_eval_only` 键，`+` 前缀会报错，所以全部改用 `++`；CPU check-config
    通过（126 步、开关读回为 true）。
  - method run 的离线评测还没排，677 开始后再排。

## 6 工作区从 phai 迁到 ailab 开发机；GPFS 上的 checkout 无故消失（2026-11-09）

**迁移**：phai 的 GPU 机器被回收，SSH 已不可达，`dataset/tau2/` 下筛好的 648 道题 pack 和它的 `decisions.json`
只存在那台机器上，没有副本，视为丢失（原始题和筛选流程仍在：HF 的
`inclusionAI/AReaL-tau2-data`、[training-data.md §5](training-data.md)、`scripts/tau2/build_areal_task_pack.py`）。
新工作区在 ailab 开发机（`science-agent`）的
`/mnt/shared-storage-gpfs2/gpfs2-agent-deepresearch/lgx/areal-dev`，GPU 通过平台 `rjob`
申请（该机本身无 GPU，6 CPU / 13 GB，与同事共用 root）。工具见 当时的 `scripts/ailab/README.md`（该目录已删除；现在的
`scripts/ailab/` 是 2026-11-19 从 `scripts/astro/` 改名的新工具集）。

重建的内容与校验：checkout 浅克隆（depth 460，fork 的完整 upstream 历史会让全量克隆在 13 GB 内存上被杀）加 WSL 侧 2 个提交的
bundle，tree 与本地一致；官方 τ² `b7ea907` 与 fixed-v3 数据（三个 digest 与
[benchmark-variants.md §1.5](benchmark-variants.md) 固定值一致）；`Qwen3-4B-Instruct-2507` 固定
`cdbee75f`，13/13 文件按 HF 哈希校验；`AReaL-tau2-data` 固定 `86971dc0`，12/12 校验（874 MB 的 SFT
文件未取）。

**事故**：checkout `areal-dev/AReaL` 在 12:17–12:39 CST 之间从 GPFS 上消失，同一父目录下的
`bin/`、`models/`、 `AGENTS.md`、`_notes/` 全部完好——只少了那一个嵌套 git 仓库。排查结果：

- 不是本会话的命令（该窗口内只有传脚本、守卫测试、模型下载；守卫测试只用 `tempfile`）。
- `lgx/.git`、`.codex`、`.agents`、`.aws` 四个空目录是 Codex 的 bwrap 沙箱给可写根建的挂载点，不是 git 仓库。
- 两个 phai-relay 会话逐条核对过该窗口：它们在 `lgx/` 下只写 `lgx/sglang-qwen35-4b`，所有 Codex 事件日志里没有 提到
  `areal-dev`、`git clean` 或对其它 `lgx` 路径的 rm/rmtree。
- 嫌疑但未证实：另一线程的一个 Codex 作业 ~12:20 启动，沙箱把 `.../lgx` 整个绑为可写。只扫过命令字符串，不是证据。
- `df` 当时剩 228 GB，不是磁盘压力；同目录下任务的低盘清理门槛是 40 GB，未触发。

**根因未定**。采取的措施是让这份副本可丢弃：工具与清单搬进仓库 `scripts/ailab/`（当时的那一份），用 `install.sh` 装回机器；
`doctor.sh` 在长任务前检查 checkout / 脚本 / 工具 / 模型文件数 / 剩余空间（故意挪开文件验证过会变红）；
`rebuild-checkout.sh` 用 fork 加常驻工作区的 bundle 两分钟重建，不需要从 WSL 传输。

**11-09 14:30 的追加核查**（phai-relay-f6 会话答复）：它当时确实把整个 `.../lgx` 给了那个 Codex 作业写权限
（`PHAI_CODEX_EXTRA_WRITABLE`，作业 `ops/local-model-cache`
impl2，11:55–13:38，覆盖整个窗口），而它真正需要写的只有 `lgx/sglang-qwen35-4b`；这个配置错误它会改成只给子目录。但它 2.5 MB 的
exec 记录里匹配 `areal`、`git clean`、 `rm -rf`、`mv` 的记录是 0 条，全部删除动作锚定在 `sglang-qwen35-4b`
内，被调用脚本里的删除目标也逐个读过，`guard.py` 的根路径从 `__file__` 解析，结构上到不了 `areal-dev`。证据边界：exec 记录只含
Codex 自己发出的命令原文，脚本内部的删除要靠读脚本排除。 **根因仍未定**，但写权限边界这条已经收窄。

**rjob 的实际可用量（14:10 实测，同一会话）**：GPU **拿不到**。`llmagent_gpu`（命名空间 `ailab-llmagent`，528 卡已分
376）用户已明确不再申请，其 13:34 起的 1 卡作业被平台以"分区需要调卡"关掉；`llmagentinfra_gpu`
（`ailab-llmagentinfra`）总共只有 16 卡且占满，其中 8 卡是本账号的 rlaunch worker 在跑同事的推理服务。纯 CPU 作业可用：
`--gpu 0` 在 infra 组 64 核 / 128 GiB 稳定起来（约 40 秒），队列声明单 pod 上限 `cpu-limit: 80`、
`memory-limit: 200Gi`，组内共 384 核且常被占到 350 以上，所以要 64 核以上先打招呼。rjob 墙钟上限无人验证过，长训练前先用一个纯 CPU
的 sleep 作业压时长。坑：`rjob delete` 不要按 showname 删——命名空间共用，同名的新作业（含别人的）会被打掉，一律用完整 metadata
name。
