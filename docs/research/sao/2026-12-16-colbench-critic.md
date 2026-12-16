# ColBench 的 Critic 更新顺序与 Memory 交换实验

2026-12-16 12:20 北京时间，两个作业已提交并排队。代码版本为 `e07e6c6`。 基线
`colbench-vapo-3user-ms-w30-fmt-nocenter` 用三个用户训练，Critic 接收 Memory 和 Scenario。Actor
的优势只除以批标准差，损失按有效动作 token 取均值。两项实验均保留格式校验口径。

## 同批数据上多更新一次 Critic 有什么影响

作业 `lgx-colbench-ms-any-s42-w30-nocenter-k2-15710191` 申请 4 卡，优先级 2。 沿用基线的 30 步预热权重（seed
10042），主训 seed 42，160 步。 保持 VAPO 的长度自适应 GAE，α = 0.05，Critic λ = 1。比较 Seen-3 与 Unseen-5
的合规 Pass@1，同时查看分用户结果。

[更新顺序](../../decisions/0004-sao-implementation-semantics.md#update-order-revised-on-2026-12-16)
由 `critic_updates_before_actor` 控制。基线为 0，Actor 先更新。新实验取 2， 在同一批上更新两次 Critic，Actor
更新一次，用第一次更新后的估值。 检查 `sao_updates/actor_value_update_index` 是否为 1，并查看实际生效的更新次数。 这个比较同时改变了
Critic 总更新次数和 Actor 使用的估值时点，无法单独归因于其中一个。 结果目录为基线同级的
`colbench-vapo-3user-ms-w30-fmt-nocenter-k2`。

## 正确的 Memory 能否降低预测误差

作业 `lgx-colbench-bn160-memory-swap-1g-99728247` 申请 1 卡，优先级 2。
[冻结前向](../../../scripts/colbench/replay_memory.py)使用基线第 160 步的 Critic 与 Memory。每位用户抽 128
条训练轨迹，固定 Scenario、对话和动作， 依次使用正确 Memory、两种整块交换和两种保留用户名的统计量交换。
先按用户比较首个动作的配对均方误差和偏差，再检查逐轮估值和原始优势符号变化。 同一条轨迹的五种条件共享任务和回报，统计单位为 384 条轨迹。

输出目录为 `$D/_artifacts/bn160-swap-1216/results/`，汇总见 `summary.json`， 逐条结果见
`scores.jsonl`。GPFS 临时副本按归档清单校验，任务退出后由归档机清理。 最终 Memory 已吸收训练信息，轨迹文本经过重新编码，原始动作 token 和每步
Memory 未保存。因此只能衡量冻结模型对用户信息的依赖，无法据此估算换动作的收益或未见用户得分。
