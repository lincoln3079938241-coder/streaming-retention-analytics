# Streaming Retention Analytics — Resume Bullets V3

All bullets below are GREEN in `RESUME_EVIDENCE_MATRIX.md`. Synthetic churn and public reviews remain strictly separate.

## A. 最小改动版

### 数据分析
- 审计 5,000 行合成 churn 数据，随机森林在 1,500 行留出集取得 AUC 0.9975、F1 0.9755；行为特征消融后 AUC 降至 0.6490。
- 对 140,433 条真实评论运行 VADER，文本情感与星级代理一致率 61.20%、κ=0.357，并导出混淆矩阵与匿名分歧案例。

### 商业分析
- 分离 synthetic churn 与 public reviews 两条证据链，用消融证明近乎完美的 churn 分数主要来自合成行为结构，而非真实用户泛化。
- 比较 LDA 与 NMF 后识别 Billing/Subscription 为最大负面贡献主题（23.33%），将其转化为支付恢复实验假设而非流失原因。

### 数据产品
- 构建双轨留存分析原型：合成 churn 管线负责模型风险审计，真实评论管线负责 sentiment/topic 诊断，数据契约禁止无键用户级 join。
- 为 NLP 输出加入代理标签、模型选择、效应量和最小样本门槛，使使用者区分预测、文本诊断、统计关联与实验设计。

### AI 产品
- 从 67,358 条低星文本中识别 Billing/Subscription 主题贡献 23.33% 的 VADER 负面评论，并设计支付失败恢复 A/B 测试框架。
- 预定义 24 小时恢复率、7 天续费、重复扣费/退款护栏及约 21,094 用户样本；实验尚未执行，不报告 uplift。

### Data Science
- 用 feature ablation 审计 synthetic churn：RF AUC 从 0.9975 降至 0.6490，揭示模型对 watch hours 与 login recency 的生成结构依赖。
- 在固定 30,000 条低星样本上比较 k=4–10：NMF k=7 的 NPMI 0.163、稳定性 1.000、分离度 0.938，胜过最佳 LDA。

## B. 最佳重写版

### 数据分析
- 将异常高模型分数重构为数据审计问题：在 5,000 行 synthetic churn 上验证 AUC 0.9975，并通过行为消融将其压至 0.6490，量化外部有效性风险。
- 对 140,433 条真实评论建立 VADER—星级双标签审计，发现三分类一致率仅 61.20%，以混淆矩阵和匿名案例揭示代理标签误差。

### 商业分析
- 将“谁可能流失”和“用户抱怨什么”拆成不可连接的两套证据，阻止无共享用户键条件下的虚假客户洞察。
- 兼顾问题严重度与规模：最高负面率主题为 87.26%，Billing/Subscription 则贡献 23.33% 负面量，据此优先设计支付恢复实验。

### 数据产品
- 设计带证据门禁的 retention analytics 原型：数据来源、时间边界、ablation、sentiment agreement、topic stability 与不可推断事项均可追溯。
- 将 86 个月 Topic × Sentiment 输出设置最小 n=30 标记，并把 χ² 显著性与 Cramér's V=0.139 同时呈现，避免大样本夸大。

### AI 产品
- 把真实评论洞察转成可验证产品闭环：NMF 识别支付/订阅问题 → 定义恢复流程 → 预注册 24 小时支付恢复率与安全护栏。
- 设计 1:1 用户级 A/B 框架，规划 21,094 名合格用户、α=0.05、power=80%、MDE=2pp；明确这是 Experiment Design。

### Data Science
- 在 synthetic churn 上组合 train-only pipeline、5-fold CV、70/30 holdout 与 behavior ablation；高 AUC 被解释为生成器可分性，不是生产性能。
- 真正运行 LDA/NMF k=4–10 比较并以 coherence/stability/separation 选择 NMF k=7；Topic×VADER 关联 Cramér's V=0.139，保持非因果解释。
