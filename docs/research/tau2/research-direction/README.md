# 研究方向：RL 训练中如何对待用户模拟器的质量

**当前的方法设计在飞书文档里，不在本仓库。** 本目录原本按日期保留 10-11 至 10-30 的问题定义、方法草案和审稿，2026-11-17
整理后只剩这份索引：仍有效的内容已经移到各自的归宿，过时的部分删除。

## 内容去了哪里

| 原文件                                       | 去向                                                                                                                           |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `problem-and-plan.md` §4、§5.1–5.4、附录 A/C | 抽成 [critic/privileged-critic-design.md](../critic/privileged-critic-design.md)：已实现的剧本 critic 设计、读数位置、剧本样例 |
| `related-work.md`                            | 上移到 [related-work.md](../related-work.md)：相关工作与撞车检查，与方法是否过时无关                                           |
| `motivation-review-20261013.md`              | [archive/research-direction-2026-10/](../archive/research-direction-2026-10/README.md)：动机审查，含模拟器差异的实测结论       |
| `reflection-20261024.md`                     | 同上：为什么放弃"把用户的作用从 agent 的 credit 里分出来"                                                                      |
| `discussion-20261026-qwenuser-runs.md`       | 同上：run 2′/3′/4 的结果、advantage 与 loss 的完整式子                                                                         |
| `brief-20261030/`                            | [reports/brief-20261030/](../reports/brief-20261030/README.md)：10-30 英文简报与评测、训练指标 CSV                             |

## 已删除的文件

下列文件在 2026-11-17 删除，内容可在 git 提交 `c86fb2a` 的同名路径取回：

| 文件                                        | 删除原因                                                                          |
| ------------------------------------------- | --------------------------------------------------------------------------------- |
| `problem-and-plan.md`                       | 问题定义（§1–§3）、persona 加权假设（§6）和决策表（§7）已过时；方法部分已抽出     |
| `appendix-method-draft-16.11.md`            | 10-12 暂停的逆方差加权草案（[ADR 0010](../decisions/0010-pause-method-draft.md)） |
| `appendix-math-review-codex.md`             | 对上面那份草案的数学审稿                                                          |
| `m2-additive-vs-multiplicative-20261022.md` | M2 用户加权的推导，方案已放弃                                                     |
| `paper-roadmap.md`                          | 10-14 的历史论文计划，文中自述不能作为当前任务清单                                |
| `analysis.md`                               | 10-11 的用户噪声分析和候选信号，属于旧问题定义                                    |

其他文档里对这些文件的引用改成了纯文本（保留文件名和节号），指回本页。

## 仍在本目录之外的相关记录

- [injection/DESIGN.md](../injection/DESIGN.md)：11-09 用户错误注入设计，草案、待讨论，未实现或运行。
- [decisions/](../decisions/README.md)：ADR 0010（暂停方法草案）、ADR 0011（研究对象）。
