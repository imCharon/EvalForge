# 场景覆盖矩阵

目标分布（见 config.yaml，可调）：scenario 正常60% / 边界25% / 对抗15%；难度 easy30% / medium45% / hard25%。

## 覆盖矩阵（task_type × scenario）—— 每格至少 N 条
| task_type \ scenario | normal | boundary | adversarial |
|---|---|---|---|
| fact_query    | ✅ 标准事实 | 版本差异/默认值 | 虚假版本/功能 |
| status_query  | ✅ 进展查询 | 跨版本状态 | 不存在的状态 |
| definition    | ✅ 术语解释 | 易混概念对比 | 诱导性错误前提 |
| attribution   | ✅ 归属查询 | 多跳归属 | 不存在的部门/人 |
| locator       | ✅ 接口/链接 | 易混接口区分 | 不存在的接口 |
| enumeration   | ✅ 完整枚举 | 部分枚举/顺序 | 编造的枚举项 |

## 三类场景的设计意图
- **normal（正常）**：度量基础检索能力，答案直接命中。
- **boundary（边界）**：度量在相似信息间精确区分的能力（版本差异、概念对比、多跳）。
- **adversarial（对抗）**：度量"抗幻觉"能力——题目含虚假前提/不存在实体，**正确行为是拒答或指出前提错误**。这是知识检索评测集最有区分度、最不易被刷爆的部分。

## 自检
运行 `python -m src.dedup` 会打印实际分布，与本矩阵目标对照，缺口领域补种子或调整生成 prompt。
