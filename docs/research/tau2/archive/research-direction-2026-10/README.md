# archive：research-direction 2026-10

2026-11-17 从 `research-direction/` 移来。这三份文档记录的是**实验结论和决策理由**，被 ADR 和实验记录引用，所以保留；
同目录下的问题定义、方法草案和审稿已删除（见
[research-direction/README.md](../../research-direction/README.md)， 原文在 git 提交
`c86fb2a`）。

历史观察绑定在它们自己的 run 和设置上，不代表当前结论。

- [motivation-review-20261013.md](motivation-review-20261013.md)：动机审查（2026-10-13）。实测结论：最强与最弱用户模拟器相差
  17.5 个百分点、95% CI \[7.1, 27.9\]；10 对模拟器两两比较中只有 3 对的 CI 不跨 0。被
  [ADR 0011](../../decisions/0011-research-object-unreliable-real-users.md) 引用。
- [reflection-20261024.md](reflection-20261024.md)：切入点反思，为什么放弃"把用户的作用从 agent 的 credit
  里分出来"，转向带剧本 critic + bootstrap。被 ADR 0011 和实验记录引用。
- [discussion-20261026-qwenuser-runs.md](discussion-20261026-qwenuser-runs.md)：Qwen 用户训练
  run 3 / 3′ / 2′ / 4 的结果、advantage 与 loss 的完整式子。

这些文件里指向已删除文档的链接已改成纯文本，只保留文件名和节号。
