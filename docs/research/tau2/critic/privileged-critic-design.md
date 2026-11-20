# 剧本 critic（privileged critic）的设计

本文是**已实现**方法的设计记录：critic 在自己的输入里多读一份这道题的用户剧本（`user_scenario`），actor 不读。开关
`critic_user_scenario`，2026-10-20 合入 `codex/sao-math`（`6bf88fbd`，merge `e12482ef`）。

来源：2026-11-17 从 `research-direction/problem-and-plan.md` 的 §4、§5.1–5.4、附录 A、附录 C
抽出，原文件在同一次整理中删除，完整内容见 git 提交 `c86fb2a`。那份文件里的问题定义（§1–§3）、persona
加权假设（§6）和决策表（§7）都已过时，没有抽过来。

**当前的方法设计不在本文，也不在本仓库，而在飞书文档里。** 本文只说明剧本 critic 这一个组件是怎么设计、怎么实现、在哪些位置读数的，以及 2026-10
那次实验怎么看它的结果。

______________________________________________________________________

## 0 背景

### 0.1 问题：可验证但不可归因

用 RL 训练多轮客服 agent 时，结局 reward 由 agent 和用户共同决定。verifier
能判断任务是否完成，判断不了是谁导致了结局。用户在确认的同一句里离开（U1）、违反自己的任务或编造事实（U3）、没办完就走（U4b）时，agent 即使每一步都做对也得 0
分，负 advantage 落在 agent 此前的正确行为上。

**现象（实测）。** 同一个 Qwen3.5-4B 在 τ² Retail 上只换用户模拟器，mean@4 从 85.0%（GLM 5.3 用户）降到 65.0%（自部署
Qwen3.5-4B 用户）；agent 自身造成的失败始终是 10–15 条，用户造成的从 7 条到 45 条。最强的模拟器下，用户仍造成 29% 的失败。口径与完整主表见
[user-simulator.md §2](../user-simulator.md)：actor 固定为训练前的 Qwen3.5-4B，fixed v3 变体，官方
test 60 题 × 4 次。10 对模拟器两两比较中只有 3 对的 95% CI 不跨 0，最强与最弱模拟器相差 17.5 个百分点、95% CI \[7.1,
27.9\]（[动机审查 §1](../archive/research-direction-2026-10/motivation-review-20261013.md)）。

**设定。** PPO（带 critic），每题一条 rollout。可用的信息：对话、结局 reward，以及**模拟器里才有的用户剧本**（这道题给用户的
instruction 和 persona）。评测用固定的可靠用户，并检查 policy 合规。部署时 actor 不需要剧本；剧本只给训练时的 critic
用，所以本方法针对"用模拟器训练"，不覆盖"从真人部署中学习"。

### 0.2 用到的分解：agent 段与用户段

下面 §1.3 的"用户段""agent 段"来自这个恒等式（原 §2.4，这里只保留结论）。记 agent 第 $k$ 轮开口前的 critic 读数为 $V_k$，第
$k$ 轮说完、用户还没回复时的读数为
$U_k$（读数位置见[附录 A](#%E9%99%84%E5%BD%95-a%E4%B8%80%E6%AE%B5%E5%AF%B9%E8%AF%9D%E5%9C%A8-token-%E5%BA%8F%E5%88%97%E4%B8%8A%E7%9A%84%E6%A0%B7%E5%AD%90%E4%BB%A5%E5%8F%8A-critic-%E5%9C%A8%E5%93%AA%E9%87%8C%E8%AF%BB%E6%95%B0)），最后一轮之后
$V_{K+1}=R$。在 $\gamma=\lambda=1$、reward 只在结尾的配置下，第 $t$ 轮里 agent token $i$ 的 advantage
$R-V_i$ 可以逐项展开（中间读数正负抵消）：

$$
R-V_i=\underbrace{(U_t-V_i)+\sum_{k>t}(U_k-V_k)}_{\text{agent 段}}+\underbrace{\sum_{k\ge t}(V_{k+1}-U_k)}_{\text{用户段}}.
$$

这是恒等式，没有任何假设。工具返回是确定的数据库结果，留在 agent 段。如果 critic 在用户回复前后自洽，即
$U_k=\mathbb{E}[V_{k+1}\mid h_k^+]$（条件 (C)），用户段的条件均值为 0。

由此可以把用户带来的伤害分成两种：**伤害 1（方差）**，用户段是围绕 0 的随机波动，期望梯度不变但方差大；**伤害 2（目标被带偏）**，用户的不可靠如果是可预测的（例如
agent 一问"确认吗？"这个用户就有 40% 在同一句里 STOP），critic 准确时 $U_k$ 本身就低，这一项落在 agent 段，梯度会告诉
agent"在这个用户下问确认是坏动作"。**任何对 $J$ 无偏的 advantage 估计都改不了伤害 2**，因为伤害 2 就是 $J$ 本身；降方差的方法只能处理伤害
1。

### 0.3 为什么要给 critic 看剧本

统一 β、规则门控 β、judge 门控、截断 + bootstrap 都试过，不够用，共同原因是 **critic
不知道真相**：它只看对话，看不出用户说的话违反了剧本，也看不出 agent 的写操作不符合用户的真实意图，所以两类错误都要到结算才暴露，挤在最后一次回复的用户段里（$U$
对"提议是否正确"的 AUC 只有 0.573，见 [user-boundary-forward.md](user-boundary-forward.md)）。§0.2
的分解在恒等式层面成立，但在那个 critic 下，"用户段"并不等于"用户的作用"。各条路线的证据见
[user-error-detectors/REPORT.md](../user-error-detectors/REPORT.md)、[ppo-beta05-eval-drop/REPORT.md §5](../ppo-beta05-eval-drop/REPORT.md)，完整对比表在
`problem-and-plan.md §3`（git `c86fb2a`）。

______________________________________________________________________

## 1 方法

### 1.1 做法

critic 是独立于 actor 的模型，原本读的是和 actor 完全相同的 token 序列：system 消息（domain policy、工具列表）加对话。我们只在
critic 读的那份序列里，在对话开始前插入这道题的用户剧本：

```text
<|im_start|>system
<policy>...</policy>  # Tools ...
<user_profile>                        ← 只有 critic 读到
reason_for_call / known_info / unknown_info / task_instructions / persona
</user_profile><|im_end|>
<|im_start|>user
Hi, I want to return ...              ← 从这里起两边完全一样
```

- 剧本取自 τ² 任务的
  `user_scenario`（用户模拟器拿到的就是它，`examples/tau2/agent.py:457`），真实样例见[附录 C](#%E9%99%84%E5%BD%95-c%E5%89%A7%E6%9C%AC%E6%A0%B7%E4%BE%8B)。**不放**
  `evaluation_criteria`：没有 gold 动作序列、没有 NL 断言、没有 reward 规则。
- actor 的输入、loss、GAE 都不变。critic 的训练目标仍是 $R$（$\lambda_{\text{critic}}=1$）。
- 插在对话之前，critic 序列里此后所有位置统一偏移 $L$ 个 token，读 value 时减掉偏移即可与 actor 对齐。

### 1.2 为什么无偏

剧本 $z$ 在对话开始前就定了，不依赖 agent 的任何动作。policy gradient 定理里，减去任何不依赖当前动作的 baseline
都不改变梯度的期望、只改变方差，所以 $V_\phi(h_t, z)$ 是合法的 baseline。这与 Le
Critique（[2608.16739](https://arxiv.org/abs/2608.16739)）的约束相同：特权信息不能包含当前回答的未来
token、realized reward 或 verifier 反馈。

### 1.3 它改变了什么

critic 知道用户应该怎么做之后：

- **用户违反剧本时**（U3），价值在那次用户回复处下跌，落进用户段；
- **agent 做了不符合用户意图的写操作时**（例如该退单件却取消整单），价值在 agent 那一轮下跌，落进 agent 段；
- **用户随机地在确认时离开**（U1），仍落在最后一次回复的用户段。

于是 §0.2 的分解第一次有机会真正按"谁的错"切开。这有两个用处：

1. **更好的 baseline。** 单是 $V(h,z)$ 比 $V(h)$ 准，advantage 方差就更小。Le Critique 在单轮推理和多轮数独上都看到了
   EV 提升。
1. **让 β 只打折用户的作用。** $\lambda=1$ 时 $A_t=R-V_t$。如果用户在中途犯 U3，agent 此前正确的 token 拿到的负
   advantage 来自那一轮的用户段；只有把用户段缩掉（β），这些 token 才不被罚。旧的统一 β 失败，是因为用户段里混着 agent 的错误；剧本让 agent
   的错误移出用户段，β 就只作用在用户身上。

所以完整的方法是 **带剧本的 critic + 用户段乘 β**。β 的无偏条件仍是 §0.2 的 (C)。伤害 2（可预测的不可靠诱导 agent 少确认）在 agent
段里，这个方法不处理。

### 1.4 critic 需不需要先离线训好

不需要，直接在 PPO 里从现有初始化开始训。理由：

- **原理上**：$\lambda=1$ 时 critic 只是 baseline，不准只增加方差、不引入偏差（§1.2）。PPO 每一步都用 on-policy 的
  Monte Carlo 回报训练它，它跟着当前策略的分布走；离线拟合的是旧策略的分布。
- **经验上**：critic-only 离线训练（479、499、510）验证 EV 一直在 0 附近，最好
  0.1–0.2（[critic/README.md](README.md)）；放进 PPO 后 EV 在第 21–40 步到 0.19–0.23，最后 20 步
  0.34–0.36（[ppo-beta05-eval-drop/REPORT.md §5](../ppo-beta05-eval-drop/REPORT.md) 引的
  644 学习信号表）。
- **初始化**：沿用 [ADR 0012](../decisions/0012-critic-head-init.md)（从 policy 初始化、head bias
  取训练成功率），不做 warmup（2026-10-15 的决定）。critic 的骨干没见过 `<user_profile>`
  块，但它是普通文本，在线训练会学会用它；学没学会由 §2.2 的诊断回答。

______________________________________________________________________

## 2 实验设计（2026-10-20）

### 2.1 对照：只改 critic 的输入

同一个用户、同一个 judge、同一套配置，2×2：

|             | 普通 critic          | 带剧本的 critic                 |
| ----------- | -------------------- | ------------------------------- |
| $\beta=0.5$ | 新 run 0（对照）     | **新 run 1**（完整方法）        |
| $\beta=1$   | 新 run 3（PPO 基线） | 新 run 2（只有更好的 baseline） |

- **用户模型（2026-10-20 用户决定）**：先用 DeepSeek 261017 跑通，它比豆包 Turbo 快、便宜（642 的豆包 rollout 中位数
  378 s，631 的 DeepSeek 89 s）。代价：642（豆包，停在 step 24）不再是单变量对照，对照 run 0 要用 DeepSeek
  重跑；DeepSeek 用户在训练分布里 U3 只占约 1%，训练指标上方法能修的用户错误少，D2 仍靠 §2.2 的多模拟器数据测。user 和 judge
  是同一个模型。
- **β（2026-10-20 用户决定 β=1 和 β=0.5 都跑）**：(C) 成立时，β 取任何值都不改变期望梯度，用户段方差按 $\beta^2$ 缩小；(C)
  不成立时，偏差和 $1-\beta$ 成正比，而训练早期 critic 最不准。
- **其余（2026-10-20 用户确认）**：value head 的 bias 先用 0.6205；telecom 不进训练集，以便和已有 telecom
  结果比较；剧本块前面加一段对所有 task 都一样的说明（647 实现）。
- **先跑 run 1。** 它是完整方法，先确认能跑通、critic 学会用剧本（D1）。run 0 和它只差 critic 的输入，单变量。critic 训练不依赖
  β（target 都是 $R$），所以 run 1 和 run 0 的 critic 可以直接比较诊断指标。
- run 2、run 3 在 run 1 的诊断通过后再跑，补齐"剧本的作用"和"β 的作用"。
- 每个 run 都需要用户批准 GPU。

### 2.2 诊断：剧本有没有让用户段等于用户的作用

critic 每 10 步保存一次。训练结束后（或中途），用 run 1 和 run 0 的同步数 critic checkpoint，在**同一批有标签的轨迹**上前向，复用
`tau2-critic-boundary-20261018/` 的边界读数脚本。带剧本的 critic 输入里加剧本，普通 critic 不加。

数据：v3/v4 多模拟器轨迹（qwen 用户 U3 多、Turbo 用户 U1 多，主因和出错消息已标注）、639/640 的 U1 标签、643 的 J 输出。训练分布的
DeepSeek 用户 U3 只占约 1%，测不出第 2 项，所以必须用多模拟器数据。

判据在跑之前固定：

| #   | 检查                                           | 普通 critic 的现状          | 带剧本的 critic 通过的条件                                 |
| --- | ---------------------------------------------- | --------------------------- | ---------------------------------------------------------- |
| D1  | 训练中的 EV（以 outcome 计）                   | run 0 同步数的值            | 同步数窗口均值高 ≥ 0.05                                    |
| D2  | 标注为 U3 的那次用户回复，用户段 $V_{k+1}-U_k$ | 中间用户段约 0              | 均值 ≤ −0.2，且区分 U3 回复与正常回复的 AUC ≥ 0.7          |
| D3  | 主因是 agent 写错的失败，跌幅落在哪            | 主要在最后一次回复（$R-U$） | 落在最后一次回复的比例降到一半以下，跌幅前移到写错的那一轮 |
| D4  | $U$ 对"提议是否正确"的 AUC                     | 0.573                       | ≥ 0.65                                                     |

- D2、D3 都不通过：剧本没有让 critic 分开两类错误，β 部分没有依据，方法退化为"更好的 baseline"，看 run 2 是否还有收益。
- D1 不通过：critic 没学会用剧本，先查输入构造和对齐。

### 2.3 训练结果怎么读

- 主指标：固定可靠用户上的 eval 成功率（Airline/Retail/Telecom 分开），以及写前确认率等 policy 合规指标。
- run 1 对 run 0：带剧本是否让 β 不再伤 Retail（631 的主要问题）。
- 单 seed；按 task 聚类给区间，窗口在跑前固定。

### 2.4 实现

实现方式：Codex 实现，Claude review，测试先红后绿。

1. critic 输入构造：从任务取 `user_scenario`，渲染 `<user_profile>` 块，只插进 critic 的序列；记录偏移 $L$，value
   读数减去 $L$ 后与 actor 位置对齐。测试：插入前后 actor 输入逐 token 不变；对齐后 critic 的 $V_t$、$U_k$
   位置与不插入时一一对应；`evaluation_criteria` 的任何字段都不出现在 critic 输入里。
1. 配置开关放在 tau2 的配置类（`examples/tau2/utils.py`），不改 `areal/api/cli_args.py`。
1. 序列长度：剧本一般几百 token，只加在 critic 侧；检查 critic 的 max length 和显存。

**状态（2026-10-20）**：pueue 645（Codex）实现，Claude review 后合入
`codex/sao-math`（`6bf88fbd`，merge `e12482ef`）。

- 开关 `critic_user_scenario`，与 `user_boundary_detector` 互斥，可与 `user_td_beta` 同开。
- 剧本作为独立的 system 消息放在 critic 序列**最前面**（不是 §1.1 示意的插进原 system 消息），每条样本只整体右移 $L_i$。critic
  前向后逐行丢掉前 $L_i$ 个读数，外部的 GAE、β、EV 都看原 shape。
- 剧本逐字段从 `task.user_scenario` 取（persona 与 domain / reason_for_call / known_info /
  unknown_info / task_instructions），不读 `Task` 的其他字段，多出字段直接报错。用真实 tokenizer
  抽查：`<|im_start|>`、`<|im_end|>` 各编码成一个特殊 token。
- 测试：先红后绿；故意错一位对齐时测试变红；CPU 主套件 372 passed。没有在 GPU 上跑过。
- 长度：剧本 Airline 中位 416、最长 1917 token，Retail 中位 784、最长 1532 token。按 642 保存的 2991 条序列算，2
  条加剧本后超过 critic 的 `max_tokens_per_mb=32768`，而单条超出时 micro-batch 分配会直接报错。所以 run 配置把
  critic 的 `max_tokens_per_mb` 提到 36864（vLLM `max_model_len=32768`，加最长剧本也不超过
  34685），actor 不变。

______________________________________________________________________

## 3 已有结果（run 649，2026-10-20）

正式 run 是 pueue 649 `ppo-formal-privileged-beta1`（带剧本的 critic，β=1，DeepSeek 261017 用户和
judge，代码快照 `src-af9d6042`）。

- **中途（第 100 步）**：eval overall 38.5% → 45.75%，其中 Retail 42.5% → 60.0%（配对 +17.5pp，95% CI
  \[6.3, 28.8\]），Airline 和 Telecom 持平；EV 升到 0.44–0.49。诊断见
  [ppo-privileged-649-midrun/REPORT.md](../ppo-privileged-649-midrun/REPORT.md)。
- **跑完（第 120 步）**：overall 52.5%（Airline 22.5、Retail 65.6、Telecom 54.4），同一步基线 v3 为 50.5%。

**这组数字不能归因到剧本 critic**：没有同一用户后端下的标准 critic 对照（run 3）。后续 2×2 的结论见
[10-30 简报 §4–5](../reports/brief-20261030/BRIEF.md)——剧本 critic 的 EV
提升较稳定，评测收益未稳定复现。剧本噪声是否能当作用户可靠度的信号，[剧本 critic case study](../privileged-critic-case-study/REPORT.md)
和 [10-24 反思](../archive/research-direction-2026-10/reflection-20261024.md) 给出了否定的证据。

**已知风险**：剧本里有订单号、用户真实意图，比用户身份多很多信息；它不是 `evaluation_criteria`，但 pack
里的剧本常常写出逐步流程和参数（见[附录 C](#%E9%99%84%E5%BD%95-c%E5%89%A7%E6%9C%AC%E6%A0%B7%E4%BE%8B)末尾）。对
baseline 的无偏性没有影响（剧本在 episode 开始前就固定了），但论文里不能把它说成"只给了用户身份"。

______________________________________________________________________

## 附录 A：一段对话在 token 序列上的样子，以及 critic 在哪里读数

方法要在"agent 说完、用户还没回复"这一刻读一次 critic。这一刻对应训练序列里的哪个 token，取决于 chat template、loss mask 和
critic 的输出约定。本节把这三件事讲清楚，前面的公式都用这里定义的位置。

**chat template 是什么**。语言模型只读一条 token 序列，不认识"system / user / assistant /
tool"这些角色。多轮对话要先按一套固定规则拼成一条字符串，用特殊 token 标出每条消息的开始、结束和角色，这套规则就是 chat template。它随
tokenizer 发布（`tokenizer_config.json` 里的 Jinja 模板），训练和推理必须用同一套，否则模型看到的格式和它学过的不一样。

我们用的是 Qwen3-4B-Instruct-2507（revision `cdbee75f`）自带的模板，规则是：

- 每条消息写成 `<|im_start|>{角色}\n{内容}<|im_end|>\n`。`<|im_start|>`（id 151644）和 `<|im_end|>`（id
  151645）是单个特殊 token。
- system 消息里放 tau2 的 policy，后面接 `# Tools` 段，列出全部工具的 JSON schema。
- agent 调工具时，在 assistant 内容里写
  `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`。
- **工具返回也用 `user` 角色**，内容包在 `<tool_response>…</tool_response>` 里。所以只看角色 token
  分不出"用户回复"和"工具返回"，要看 `<tool_response>` 或原始消息的 role。
- 轮到 agent 时，模板先追加 `<|im_start|>assistant\n`（generation prompt），模型从这之后开始生成，直到生成
  `<|im_end|>` 为止。

用这个模板渲染一段简化的 tau2 对话（policy 和工具列表省略），得到的字符串是：

```text
<|im_start|>system
<policy>...</policy>

# Tools
...（工具 schema 与调用格式说明）...<|im_end|>
<|im_start|>user
Hi, I want to cancel reservation EHGLP3.<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_reservation_details", "arguments": {"reservation_id": "EHGLP3"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"reservation_id": "EHGLP3", "cabin": "basic_economy"}
</tool_response><|im_end|>
<|im_start|>assistant
Your reservation is basic economy without insurance, so it cannot be cancelled.<|im_end|>
<|im_start|>user
OK, thanks. ###STOP###<|im_end|>
```

**训练序列和 loss mask**。AReaL 的 tau2 配置用 `chat_template_type: concat`：一个 episode 是一条 token
序列，每次 agent 生成都在前文后面接上，前文的 token 原样保留，不重新渲染。每个 token 带一个 `loss_mask`（下文叫 raw mask）：agent
生成的 token（包括它生成的 `<|im_end|>`）为 1，system、用户、工具返回和模板插入的 token 为 0。最后那条用户结束消息（如
`###STOP###`）不在序列里，序列停在 agent 最后一次生成的 `<|im_end|>`。

**value\[i\] 的含义**。critic 和 policy 一样是 causal 模型，对序列的每个位置都输出一个数。位置 $i$ 的输出读过了第 $0..i$ 个
token，所以 value\[i\] 是"站在 token $i$ 之后这个状态上"对最终 reward 的预测；同一位置上 policy 预测的是下一个 token
$x_{i+1}$。

**rolled mask：哪些位置参与 loss**。训练在位置 $i$ 学的是"预测 $x_{i+1}$"，所以位置 $i$ 参与 loss 当且仅当 $x_{i+1}$
是 agent 生成的。代码把 raw mask 左移一位得到 rolled
mask：$\mathrm{roll}[i] = \mathrm{raw}[i+1]$（`actor.py:226-227`）。只有 mask 左移，value
本身不移。actor loss、token 级 GAE（`gae.py:27`，跳过 mask 为 0 的位置，等价于 SAO 的 Skip-Observation GAE）和
critic loss（`critic.py:178-195`）都只用 rolled mask 为 1 的位置。用户 token 和工具返回 token 上的 value
也会被算出来，但没有 target，不训练也不使用。

**位置定义**。设 agent 第 $t$ 轮的生成段占位置 $a..b$（$x_a$ 是第一个生成 token，$x_b$ 是生成的 `<|im_end|>`）：

| 记号      | 位置            | 这个 token 是什么                                                               | 读到了什么                              | 现在是否训练     |
| --------- | --------------- | ------------------------------------------------------------------------------- | --------------------------------------- | ---------------- |
| $V_t$     | value\[$a-1$\]  | generation prompt `<\|im_start\|>assistant\n` 的最后一个换行（模板插入，raw=0） | agent 开口之前的全部上下文              | 是（roll=1）     |
| —         | value\[$b-1$\]  | agent 生成内容的最后一个 token（如 `.` 或 `</tool_call>`）                      | 整句话，但还没看到 agent 决定在这里结束 | 是（roll=1）     |
| $U_t$     | value\[$b$\]    | agent 生成的 `<\|im_end\|>`（raw=1）                                            | 整句话及结束标记，还没看到用户回复      | **否**（roll=0） |
| $V_{t+1}$ | value\[$a'-1$\] | 下一轮 generation prompt 的换行（$a'$ 是下一段的起点）                          | 用户回复之后的上下文                    | 是               |

注意 agent 的第一个生成 token 不是换行：`<|im_start|>assistant\n` 整段是模板插入的，换行只是"agent 开口之前"上下文的最后一个
token，$V_t$ 在那里读。`<|im_end|>` 的 raw=1、roll=0 有两层意思："生成 `<|im_end|>`"这个动作在位置 $b-1$ 上训练；位置
$b$ 本身的输出不进任何 loss，因为它的下一个 token 是模板。

**一个真实片段**（PPO v3 rollout `rollout/0/202.jsonl`，episode `2817075289978133925`，0-based
下标；省略号处见 `_artifacts/.../tau2-token-positions-20261016/selected-token-dumps.md`）：

```text
位置   token            raw roll  说明
4944   <|im_start|>      0   0    模板
4945   assistant         0   0    模板
4946   \n                0   1    模板          ← V_t = value[4946]
4947   To                1   1    agent 生成的第一个 token
 ...
5010   .                 1   1    agent 生成     ← value[b-1]
5011   <|im_end|>        1   0    agent 生成     ← U_t = value[5011]
5012   \n                0   0    模板
5013   <|im_start|>      0   0    模板
5014   user              0   0    模板
5015   \n                0   0    模板
5016   Sure              0   0    用户回复开始
 ...
5045   <|im_end|>        0   0    用户回复结束
5046   \n                0   0    模板
5047   <|im_start|>      0   0    模板
5048   assistant         0   0    模板
5049   \n                0   1    模板          ← V_{t+1} = value[5049]
5050   <tool_call>       1   1    下一轮 agent 生成
```

**在真实数据上的核对**（2026-10-16，Codex 报告
`_artifacts/AReaL/codex-sao-math/tau2-token-positions-20261016/codex-report.md`，Claude
独立重跑）：PPO v3 `rollout/0` 的 251 个 episode、2,683 个生成段，全部以生成的 `<|im_end|>` 结尾，全部满足
$\mathrm{roll}[a-1]=1$、$\mathrm{roll}[b-1]=1$、$\mathrm{roll}[b]=0$，违例 0 个。生成段之间的间隔有 977
个是用户回复、1,455 个是工具返回，另有 251 个是 episode 的最后一次生成。所以每个 episode 平均有
$(977+251)/251 \approx 4.9$ 个用户边界需要读 $U_t$，工具边界不读。outcome reward 加在最后一段的 $b-1$
位置（`trajectory.py:29-57` 取 rolled mask 的最后一个位置）。

**$U_t$ 用 value\[$b$\]，不用 value\[$b-1$\]**。在位置 $b-1$，agent 还要决定是在这里结束（生成
`<|im_end|>`）还是继续写。记 $\mathrm{EOS}$ 为 `<|im_end|>`，按全概率公式，真实的 value 函数满足（$\gamma=1$，中间没有
reward）：

$$
V(s_{b-1}) = \pi(\mathrm{EOS} \mid s_{b-1})\, V(s_b) + \sum_{x \neq \mathrm{EOS}} \pi(x \mid s_{b-1})\, V(s_{b-1} \oplus x)
$$

其中 $s_{b-1} \oplus x$ 表示在 $s_{b-1}$ 后面接上 token
$x$。只有当结束几乎确定（$\pi(\mathrm{EOS}\mid s_{b-1}) \approx 1$）时才有
$V(s_{b-1}) \approx V(s_b)$。上面那批数据里，生成 `<|im_end|>` 的概率中位数是 0.99999917，但 2,683 段里有 180
段低于 0.9，而且**全部在用户边界上**（工具边界最低是 0.997）。也就是说，恰恰在方法要读 $U_t$ 的位置，"说到这里就停"本身是 agent
的一个有随机性的决定。用 value\[$b-1$\] 当 $U_t$，会把这个决定的一部分算进用户段。所以 $U_t$ 取
value\[$b$\]，代价是这个位置现在不训练，要在 critic loss 里补上。

______________________________________________________________________

## 附录 C：剧本样例

critic 前缀就是下面这样的文本。它和用户模拟器拿到的 `str(task.user_scenario)` 完全一样，外面套上 `<user_profile>`
块。Token 数用 Qwen3 tokenizer 计算，包括首尾的特殊 token。训练 pack 里的剧本长度：airline 中位数 416、最长
1917；retail 中位数 784、最长 1532。

**官方 airline_0（150 token）**：

```text
<|im_start|>system
<user_profile>
Instructions:
	Domain: airline
	Reason for call:
		You want to cancel reservation EHGLP3.

		It may be more than 24 hours after booking, but it is ok because you were out of town for that time.
	Known info:
		You are Emma Kim.
		Your user id is emma_kim_9957.
	Task instructions:
		If Agent tells you that cancellation is not possible,
		mention that you were told that you didn't need to get insurance because your previous trip was booked with the same agency with insurance.

		You don't want to cancel if you don't get a refund.
</user_profile><|im_end|>
```

**pack airline_1147（416 token，airline 的中位长度）**：

```text
<|im_start|>system
<user_profile>
Instructions:
	Domain: airline
	Reason for call:
		Upgrade cabin class from basic economy to economy for existing reservation
	Known info:
		user_id: anya_anderson_8585, reservation_id: 2KZLFK, current_cabin: basic_economy, desired_cabin: economy, payment_method: credit_card_4619444
	Task instructions:
		You are Anya Anderson, a gold member with user_id 'anya_anderson_8585'. You have a basic economy reservation (reservation ID: 2KZLFK) for a one-way trip from Boston (BOS) to Phoenix (PHX) on May 16, 2024, with a connection in Orlando (MCO). You want to upgrade to economy class for more comfort and flexibility.

		Your task is to:
		1. Contact the airline agent and provide your user_id when asked: 'anya_anderson_8585'
		2. Tell the agent you want to upgrade your reservation from basic economy to economy class
		3. Provide your reservation ID when asked: '2KZLFK'
		4. When the agent explains the price difference, confirm that you understand and want to proceed
		5. When asked for a payment method, provide one of your credit cards: 'credit_card_4619444'
		6. Confirm the modification when the agent requests final confirmation
		7. After the modification is completed, thank the agent

		Important guidelines:
		- Be clear that you want to upgrade the cabin class to economy, not change the flights
		- You are willing to pay the price difference
		- If asked about baggage, mention that you don't need to add any checked bags at this time
		- Answer any verification questions truthfully based on your user information
</user_profile><|im_end|>
```

**pack retail_492（784 token，retail 的中位长度）**：

```text
<|im_start|>system
<user_profile>
Instructions:
	Domain: retail
	Reason for call:
		Customer wants to cancel all pending orders and update addresses across multiple orders
	Known info:
		{"name": {"first_name": "Iris", "last_name": "Cox"}, "user_id": "iris_cox_9643", "email": "iris.cox7821@example.com", "order_ids": ["#W3310761", "#W6417791", "#W7904368"], "order_items": [...5 个商品及其选项...]}
	Task instructions:
		**User Goals:**
		1) Cancel ALL pending orders - customer has multiple orders with different statuses and wants to cancel every order that is still pending
		2) Update shipping addresses on all three orders - customer recently moved and needs to change the delivery address on all their orders to the new address

		**Details:**
		- Customer has 3 orders total: 2 pending orders and 1 delivered order
		- Customer wants to cancel both pending orders with reason 'no longer needed'
		- Customer needs to update addresses on all 3 orders to new address: 742 Elm Street, Apt 5B, Seattle, WA 98101
		- Customer will authenticate via email: iris.cox7821@example.com

		**Constraints & Behavior:**
		[Pattern A] User behavior: User mentions ALL goals at once in the first message - ...
		- User will confirm each cancellation when prompted
		- User will provide new address details when asked
		- For address updates, user wants the same new address applied to all orders
		Update the shipping addresses of my eligible pending orders before cancelling them. Do not change my default profile address.
		Whenever you give an address, the country is USA (say exactly "USA").
</user_profile><|im_end|>
```

（retail_492 的 `order_items` 和 `[Pattern A]` 那一行在这里有删节，critic 实际读到的是全文。）

**要注意的一点**：pack 里的剧本比官方任务详细得多。它常常写出逐步的流程（"1. 提供 user_id……6.
确认修改"）、要用的参数（取消原因、新地址），有时还写了操作顺序（"先改地址再取消"）。这虽然不是
`evaluation_criteria`，但已经接近正确的动作序列，critic 几乎能直接判断 agent 每一步对不对。对 baseline 的无偏性没有影响（剧本在
episode 开始前就固定了），但论文里不能把它说成"只给了用户身份"，应该写成"给了用户模拟器拿到的全部剧本，其中可能含有接近解答的步骤"。
