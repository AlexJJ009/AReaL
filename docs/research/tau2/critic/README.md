# critic 实验

critic-only 训练了好几轮（479、499、510），验证集上的 EV 一直在 0 附近，最好也只有 0.1–0.2。这里记录扩数据、value
head、数据配比、EV 上限和 case study。

- [privileged-critic-design.md](privileged-critic-design.md)：剧本 critic 的设计——做法、无偏性、token
  序列上的读数位置（附录 A）和剧本样例（附录 C）；2026-11-17 从 `research-direction/problem-and-plan.md` 抽出。
- [critic0-expanded-data.md](critic0-expanded-data.md)：critic₀ 扩数据实验（478–480）。
- [value-head.md](value-head.md)：优化器与 value head（决策见
  [ADR 0012](../decisions/0012-critic-head-init.md)）。
- [ev-ceiling.md](ev-ceiling.md)：只按题目身份预测时的 EV 上限。
- [ev-ceiling-explainer.md](ev-ceiling-explainer.md)：解释方差（EV）与"按题目身份预测的上限"。
- [data-mix.md](data-mix.md)：critic 训练数据配比（决策见
  [ADR 0013](../decisions/0013-critic-data-mix.md)）。
- [ev-case-study.md](ev-case-study.md)：critic EV case study；对应
  [issue](../issues/2026-10-14-critic-ev-case-study.md)。
- [critic-accuracy-and-ppo.md](critic-accuracy-and-ppo.md)：critic 不准时 PPO
  能不能训——文献调研、多轮工具调用场景下 critic 在学什么、研究缺口与当前 PPO 的诊断计划。
- [user-boundary-forward.md](user-boundary-forward.md)：PPO / SAO critic 在
  agent→用户边界上的离线前向（$U$ 能否反映提议质量、 用户段意外落在哪里）。
- SAO 使用的 critic：[sao-runs.md](../sao-runs.md)。
