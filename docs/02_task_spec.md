# 任务规格说明书

## 1. 单条用例数据结构
权威定义见 `schema/testcase.schema.json`。关键字段：

| 字段 | 说明 |
|---|---|
| id | `kr-0001` 格式，全局唯一 |
| task_type | 6 类任务之一 |
| difficulty | easy / medium / hard |
| scenario | normal / boundary / adversarial |
| question | 题面 |
| context | 给定上下文（closed-book 模式必填，取自 kb.jsonl） |
| ground_truth.answer | 标准答案；unanswerable 类填"无法确定/信息不足" |
| ground_truth.answer_aliases | 可接受的等价表述 |
| ground_truth.answer_type | entity/number/url/enum/boolean/short_text/unanswerable |
| ground_truth.judge_method | 判分方法（见下） |
| metadata | source / created_by / version_added / review_status / quality_score |

## 2. 判分方法（judge_method）—— 对应 FAQ Q2 的分层真值策略
| judge_method | 适用 | 实现 |
|---|---|---|
| exact_match | 严格唯一答案 | 字符串全等 |
| alias_match | 实体/数字/枚举固定值 | 答案或别名是否为回答子串 |
| numeric_tolerance | 数值带误差 | 相对容差内即算对 |
| llm_judge | 语义性、开放表述 | LLM-as-Judge 判语义等价 |
| unanswerable_check | 对抗/不可答 | LLM 判断模型是否正确拒答 |

判分优先级：能用本地规则（exact/alias/numeric）判的不调用 LLM，省成本且稳定；语义题与对抗题才走 LLM。

## 3. 输入输出规格
- 输入给被测模型：`closed_book` 时为「已知信息：{context}\n\n问题：{question}」；`open_book` 时仅 question。
- 系统提示统一要求：直接简洁作答，信息不足时明确说"无法确定"，禁止编造（见 `src/run_eval.py: ANSWER_SYS`）。
- 被测模型输出：自由文本，由判分器归一化为 correct ∈ {0,1}。

## 4. 指标
- 总体准确率、分场景准确率、分难度准确率（`reports/eval_summary.csv`）。
- 区分度：好的评测集应让不同模型准确率拉开差距，且对抗题准确率明显低于正常题。
