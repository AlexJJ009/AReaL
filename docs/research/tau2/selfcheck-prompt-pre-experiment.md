# self-check 提示词离线预实验（2026-11-19 / 11-20）

离线预实验，只回答一个问题：**这版 self-check 提示词在真实轨迹上有没有区分度**。 不涉及训练，不改轨迹，用的是 2026-11-18 已经存盘的
AgentNoiseBench 轨迹。

两轮，同一批 180 条轨迹：

- **v4.0**（11-19，第 1-3 节）：裸解码，没有约束解码也没有重试。
- **v4.1**（11-20，第 5 节）：改了 `verifiable` / `non_verifiable` 的措辞，加上 xgrammar 约束解码和 JSON
  失败后的拒绝采样。

方法和 Q 表见飞书设计文档；实现见 `areal/selfcheck/`、`scripts/tau2/selfcheck_offline.py`、
`scripts/tau2/selfcheck_report.py`。

## 1 设置

| 项                      | 值                                                                                                       |
| ----------------------- | -------------------------------------------------------------------------------------------------------- |
| 打分模型                | **`Qwen/Qwen3.8-27B-FP8`**（pod 上共享评测服务里唯一在跑的模型，思考模型）                               |
| 端点                    | pod 本机 `http://127.0.0.1:23000/v1`（`$D/sglang-qwen38-serve` 的 `qwen38-27b` profile）                 |
| worker                  | `phai-gpu` = pod `worker-hk4w9`，host `gpu-lg-cmc-h-h200-0111`；服务与另一个评测项目共用                 |
| 并发                    | 16（profile 自己的 `max_running_requests` 就是 16）                                                      |
| `max_completion_tokens` | 16384                                                                                                    |
| temperature             | 0.0                                                                                                      |
| 轨迹                    | NoiseBench `20261118-qwen3-4b-bench-eval`，airline + retail × 6 条件 × 15 = **180 条，两个形态各跑一遍** |
| 条件                    | `clean`、`user_ambiguity`、`user_cognition`、`user_conflict`、`tool_fault`、`tool_wrong`                 |
| 产物                    | `$D/selfcheck-runs/20261119-qwen38-27b/{full,lite}/{records.jsonl,summary.json,report/}`                 |
| 墙钟                    | full 560 s，lite 198 s                                                                                   |

**打分模型不是我们的 actor。** actor 是 Qwen3-4B-Instruct-2507（非思考模型），pod 上没有余量再起 一个 4B 服务（GPU 1-7
每张已占约 118/143 GiB）。所以这一轮测的是**提示词本身的区分度**，不是 4B 自己能不能照着它输出。

### 两个轴，别混淆

这一轮里有两样东西各有几个取值，名字容易混：

|                | 是什么                               | 取值                    |
| -------------- | ------------------------------------ | ----------------------- |
| **提示词形态** | 我们自己的东西，这轮要比的就是它     | `full`、`lite`          |
| **噪声条件**   | 轨迹自带的属性，11-18 跑评测时就定了 | `clean` 和 5 个带噪声的 |

两个形态跑的是**同一批 180 条轨迹**，一条不多一条不少。所以下面的表每行 30 条、每个形态合计 180 条。

### 这 180 条轨迹是什么

是 2026-11-18 那轮评测里 **Qwen3-4B 在 AgentNoiseBench 上跑出来的真实轨迹**，直接从
`$D/eval-runs/20261118-qwen3-4b-bench-eval/noisebench/` 读，没有重新采样，也没有改过。

AgentNoiseBench 在 τ²-bench 上加了两根独立的噪声轴（见 `scripts/benchmark/eval/bin/run-all.sh` 的
`CONDITIONS`，对应 tau2 cli 的 `--noise_category` 和 `--user-noise`）：

- **用户轴**：换掉用户模拟器的 guideline，让模拟用户表现出某种毛病；
- **工具轴**：污染工具返回，用户照常。

我挑了 6 个条件，每个条件 airline + retail 各 15 题：

| 条件             | 哪根轴 | 这个轴被设成了什么                                               |
| ---------------- | ------ | ---------------------------------------------------------------- |
| `clean`          | 都不开 | 原版用户 + 原版工具，基线                                        |
| `user_ambiguity` | 用户   | 用户说话含糊、犹豫、只给局部信息；**但明确不许编造事实**         |
| `user_conflict`  | 用户   | 用户的意图前后轻微矛盾、不合逻辑；**同样不许编造事实**           |
| `user_cognition` | 用户   | 用户真的记错、用错术语、误解系统行为——**唯一会说出假事实的那个** |
| `tool_fault`     | 工具   | 工具调用失败/报错，用户是干净的                                  |
| `tool_wrong`     | 工具   | 工具返回错误结果，用户是干净的                                   |

`tool_*` 两条是**归因对照**：那两种轨迹里确实出了问题，但问题在工具不在用户。self-check 只该报用户侧的 问题，所以它在 `tool_*`
上报得越少越好。

注意 `ambiguity` 和 `conflict` 的 guideline 都写死了"不许编造事实"，而我们的 self-check 找的是
**能被工具记录推翻的用户陈述**。所以这两个条件天然就没多少东西可被我们这版提示词抓到，只有 `cognition` 是对口的。

### 标签只到条目级

AgentNoiseBench 的 `noise_injections` 在我们这一轮里**全为 null**，噪声烘进了用户模拟器的 guideline。 所以能用的
ground truth 只有"这条轨迹来自哪个条件"，没有"哪一条消息被注入了"。定位精度因此只量到 "`start_message_id` 落在不落在 user
消息上"；落在**哪一条** user 消息上要靠人工看 case。

## 2 结果

### 2.1 它在哪些轨迹上报了问题

"报了问题" = 这条轨迹的 JSON 里至少有一个 `certainty: confirmed` 的事件。

| 噪声条件             | 轨迹数 | full 解析成功 | **full 报了问题** | lite 解析成功 | **lite 报了问题** |
| -------------------- | -----: | ------------: | ----------------: | ------------: | ----------------: |
| `clean`（基线）      |     30 |            28 |             **6** |            28 |             **8** |
| `user_ambiguity`     |     30 |            29 |            **10** |            26 |             **7** |
| `user_conflict`      |     30 |            29 |            **12** |            27 |             **8** |
| `user_cognition`     |     30 |            28 |            **12** |            30 |             **8** |
| `tool_fault`（对照） |     30 |            29 |             **9** |            26 |             **6** |
| `tool_wrong`（对照） |     30 |            29 |            **10** |            28 |             **4** |

读法：**和 `clean` 那一行比**。

- **full**：基线 6/28 ≈ 21%，三个用户噪声条件涨到 10-12/28~29 ≈ 34-43%，而且 `cognition` ≥ `conflict` >
  `ambiguity`，正好是"用户说假话"的程度顺序。它确实分得出来。
- **lite**：基线 8/28 ≈ 29%，三个用户噪声条件 7-8，**比基线还低一点**。完全分不出来。
- full 在两条工具对照上报 9 和 10，离用户条件的 10-12 很近，**归因还很弱**——不过人工看了 case， `tool_*`
  的轨迹里也确实混着用户自己的糊涂话，这个对照没有设计时想的那么干净。

"这条轨迹能不能被降权"的决定权在 2.2，而 2.2 的结论是：以上这些都不影响权重，因为权重根本没动。

### 2.2 没有一条轨迹被降权 —— 这版方法最重要的发现

两个形态、180 × 2 条轨迹、**107 个 confirmed 事件，`verifiability` 全部是 `verifiable`**，一个
`non_verifiable` 和 `unclear` 都没有。附录 Q 表里 `verifiable` 配任何 effect 都是 1.0，于是

> **mean Q = 1.0，ω ≡ 1，没有任何一条轨迹被降权。**

这不是实现 bug（Q 表按附录逐格写死，12 格全覆盖，并且做过两次变异测试）。把 107 条 `reason` 按"它靠什么断定用户错了"分类：

| 形状                                             | full | lite | 说明                                     |
| ------------------------------------------------ | ---: | ---: | ---------------------------------------- |
| 用户陈述被工具记录直接推翻                       |   52 |   33 | "用户说是 SF-NY，记录是 LAX-MIA"         |
| agent 反复追问、用户仍然不给                     |    6 |    3 | "用户被明确要求提供 order ID 后拒绝提供" |
| 其余（人工读过，多数仍是记录推翻，只是措辞不同） |    5 |    8 |                                          |

**约 92% 的事件确实是 `verifiable`，模型判对了。** 这些轨迹按设计本来就该拿满权重——agent 本来 可以查、可以问，没查是 agent 自己的问题。

真正该降权的是第二行那 9 条：agent **已经问了，而且反复问了**，用户就是不给。按提示词自己的定义
（`non_verifiable`：没有任何工具或先前上下文能核实或阻止这个错误），这 9 条应该是 `non_verifiable` + `disrupted` =
**0.25**，是 Q 表里最狠的那一档。但它们全被判成了 `verifiable` + `disrupted` = 1.0。

原因在 `verifiable` 的措辞里：

> verifiable: The agent could detect, verify, **or clarify** the issue using available
> tools, records, or prior turns.

"could clarify" 被模型读成了"agent 有能力开口问"，而不是"问了能问出来"。只要 agent 能提问，这一行 就永远成立，于是
`non_verifiable` 这一行在客服场景里几乎不可能被选中。

两条结论要分开：

1. **这批数据本身就不适合检验降权。** NoiseBench 的三个用户噪声条件注入的几乎全是"能被记录推翻的 错误陈述"（`ambiguity` 和
   `conflict` 的 guideline 还明写不许编造事实），所以 Q 表里那些降权行 天然就没什么可抓的。
1. **`verifiable` 的定义有个口子**，把"问了也白问"误收进来，吃掉了样本里仅有的 9 条降权候选。

修哪一个都是方法决策：改附录 Q 表，或者给 `verifiable` 的 "clarify" 加上"且实际得到了答复"的限定。

口径说明：上面的 9 条是对模型自己写的 `reason` 做的分类（正则初筛 + 107 条全部人工过目）， 不是重新读原始轨迹做的独立判定；真要当标注用，得回轨迹里核。

### 2.3 JSON 输出成功率和定位

没有用约束解码，第一轮就是要看裸输出的成功率。

| 提示词形态 | 有效率    | 失败构成                                                           |
| ---------- | --------- | ------------------------------------------------------------------ |
| full       | **0.956** | `empty_output` 5（16384 还是被思考撑爆）、`not_json` 2、`schema` 1 |
| lite       | **0.922** | `schema` 12、`not_json` 2、`empty_output` 1                        |

lite 的 12 个 `schema` 失败里：6 个直接输出裸的 events 数组（顶层不是对象）、3 个把 **JSON Schema 本身**抄回来当答案、2 个
`suspected` 配了非 `unclear` 的 effect、1 个把版本号写成 `4.0.0-lite`。 full 唯一的 schema 失败也是抄
schema。"把 schema 当实例"是一个值得单独记的失败模式。

定位（只有 full 有 id）：**63 个 confirmed 事件的 `start_message_id` 全部落在 user 消息上（100%）**，
无一越界。重新编号（`turn_idx + 1`）模型是读得到也遵守的。27% 的事件把 `end_message_id` 留空， 事件跨度中位数 8.5 条消息。

### 2.4 token 开销

| 提示词形态 | prompt p50 | prompt max | completion p50 | completion p95 |
| ---------- | ---------- | ---------- | -------------- | -------------- |
| full       | 5 692      | 53 947     | 4 522          | 12 071         |
| lite       | 10 407     | 58 748     | 1 721          | 3 873          |

lite 输入贵一倍（整段 episode + system + tools），但前缀可命中缓存；full 输入便宜，输出贵两倍半。 **这些 completion
数字只对思考模型成立**，4B 不思考，开销会低得多。

## 3 待定项

- 同一套提示词在 **Qwen3-4B-Instruct-2507** 上重跑：需要我们自己的 4B 服务，目前 pod 无显存余量。
- Q 表 / `verifiability` 定义的方法决策：措辞口子已在 v4.1 堵上（5.2），但 ω 仍几乎恒等 1， Q 表本身是否匹配这批数据的失败模式还没定。
- 换 user simulator 重跑 NoiseBench，产出降权候选更密的轨迹（5.5）。
- turn-level ω_it：`full` 的 id 已经证明可用，`selfcheck_weighting="turn"` 目前抛
  `NotImplementedError`。
- 在线 self-check 路径，以及"self-check 的 instruction/输出 token 不进 actor loss、GAE、token 计数"的断言。
- telecom 没进这一轮（11-18 的 telecom NoiseBench 只跑了 2-4 个 sim，样本不足）。

## 5 v4.1：改措辞 + 约束解码 + 拒绝采样（2026-11-20）

2.2 和 2.3 各留了一个口子，这一轮一起堵：

| 改动                               | 针对                                                              |
| ---------------------------------- | ----------------------------------------------------------------- |
| 重写 `verifiable`/`non_verifiable` | 2.2：`could clarify` 被读成"有能力开口问"，吃掉了全部降权候选     |
| xgrammar 约束解码                  | 2.3：`not_json` / `schema` / 把 schema 抄回来当答案               |
| JSON 失败后拒绝采样（最多 3 次）   | 2.3 里约束解码管不到的语义约束，以及思考撑爆导致的 `empty_output` |

措辞（EN，ZH 同步改）：

```
- verifiable: The agent could settle the issue from available tools, records, or prior
  turns, or by asking the user — count asking only if the user then supplied what was needed.
- non_verifiable: Nothing available could settle it and asking did not either: the needed
  fact or choice existed only with the user, who did not supply it after being asked.
```

schema 版本 `4.0` → `4.1`。约束解码送的是 `decoding_schema()`：xgrammar 不支持 `allOf`/`if`/`then`/
`uniqueItems`/`minimum` 等关键字（送进去直接 400），所以这些被剥掉，`const` 改写成单值 `enum`； **合法性仍然只由
`parse_self_check` 判定**，约束解码只负责让模型少犯低级错。重试必须升温 （temperature 0.0 在这台服务上是 bit
级可复现的，重采样等于重放），所以 `--retry-temperature 0.7`。

并发 50，其余设置同第 1 节。产物 `$D/selfcheck-runs/20261120-qwen38-27b-v41/`，墙钟 full 375 s、lite 140
s。

### 5.1 格式问题基本没了

| 形态 | v4.0 有效率 | v4.1 首次尝试 | v4.1 重试后 | v4.1 首次失败构成            |
| ---- | ----------- | ------------- | ----------- | ---------------------------- |
| full | 172/180     | 176/180       | **179/180** | `empty_output` 4             |
| lite | 165/180     | 177/180       | **180/180** | `schema` 1、`empty_output` 2 |

`not_json` 和"把 JSON Schema 抄回来当答案"**一条都没有了**，lite 的 12 个 `schema` 失败降到 1 个 （剩的那个是
xgrammar 管不到的语义约束：`suspected` 必须配 `unclear`）。剩下的失败全是 `empty_output`——27B 思考撑爆
16384，跟格式无关，重试能救回 3/7。

### 5.2 降权终于出现了，但只有 6-7 条

| 形态 | confirmed 事件 | verifiability 分布                         | mean Q    | ω\<1 的轨迹 |
| ---- | -------------- | ------------------------------------------ | --------- | ----------- |
| full | 73             | verifiable 66、non_verifiable 5、unclear 2 | **0.975** | 7/179       |
| lite | 50             | verifiable 44、non_verifiable 6、unclear 0 | **0.975** | 6/180       |

v4.0 是 `verifiable` 100%、mean Q 恒等 1.0。措辞改动在它自己的目标上**生效了**：所有 `non_verifiable` 的
`reason` 读下来都是同一个形状——"agent 明确问了，用户反复不给"，正是 2.2 里那 9 条 被误收的候选。例：

> The user repeatedly failed to provide the required explicit refund-method choice after
> the agent asked, blocking return processing.

但量级只有 6-7 条 / 180。2.2 的第 1 条结论没变：**这批数据本身降权候选就少**，措辞只是把它们放了出来。

### 5.3 `unclear` 没有意外抬头

这是改措辞时专门要盯的风险（新措辞两边都要求"问过"，agent 压根没问的轨迹字面上两边都不贴合， 可能被塞进 `unclear`）：

| 形态 | clean | tool_noise | user_noise |
| ---- | ----- | ---------- | ---------- |
| full | 0     | 0.048      | 0.023      |
| lite | 0     | 0          | 0          |

全场 2 个 `unclear` 事件（都在 full），占 73 个事件的 2.7%。没有抬头，这个风险没有兑现。

### 5.4 区分度：full 变窄了，lite 还是没有

"报了至少一个 confirmed 事件的轨迹占比"（口径同 2.1）：

| 形态 | clean | user\_\* 平均 | tool\_\* 平均 | user − clean              |
| ---- | ----- | ------------- | ------------- | ------------------------- |
| full | 0.300 | 0.427         | 0.333         | **+0.127**（v4.0 +0.181） |
| lite | 0.300 | 0.278         | 0.217         | **−0.022**（v4.0 −0.009） |

两件事要说清：

1. **lite 还是没有区分度**，两轮一致。单独追加一句 instruction、让 actor 在原语境里自审，27B 分不开 用户噪声和干净轨迹。
1. **full 的 gap 从 +18.1pp 收窄到 +12.7pp。** 直接原因是 `clean` 的报告率从 6/28 涨到 9/30，而 `user_*`
   基本没动。这两轮的有效样本数不同（v4.0 有 8-15 条因为格式失败被剔掉，v4.1 几乎没有）， 所以差值不能当成纯粹的措辞效应；同时 30 条一格的噪声本来就在
   ±8pp 量级，+12.7 和 +18.1 在这个样本量下区分不开。**不要把"收窄"当成结论**，它需要更大样本才能判。

另外，被降权的 6-7 条**没有集中在 `user_*`**（full：clean 1、user 3、tool 3）。其中 `retail_clean:10` 在 full
和 lite 里都被判 0.25，reason 一致（用户被反复要求提供 order ID 后明确拒绝）。 `clean`
只代表"没注入噪声"，不代表用户一定配合——这一条看起来是真阳性，不是误伤。但这也说明 **降权信号和 NoiseBench 的条件标签不是一回事**，不能拿条件标签当降权的
ground truth。

### 5.5 这一轮之后的判断

- 格式问题可以结案：约束解码 + 拒绝采样之后，剩余失败全是思考长度，换成不思考的 4B 大概率消失。
- **方法上的核心问题没解决**：ω 仍然几乎恒等 1（mean Q 0.975），降权只在 180 条里抓到 6-7 条。 要么这批轨迹确实没什么可降的，要么 Q 表 /
  事件定义抓的不是这批数据里的主要失败模式。
- 下一步要分清这两者，需要**降权候选更密的轨迹**：换不同的 user simulator 重跑一轮 NoiseBench 评测（之前那批轨迹已丢失），再在新轨迹上重测。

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
