# EvalForge —— 知识检索评测集炼成工坊

面向 AI Agent「知识检索」领域的**半自动化评测集生产线**：构建 → 质检 → 人工基线 → 实测打分 → 失效检测 → 增量更新，形成闭环。

## 快速开始
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # 填入 OPENAI_API_KEY / DEEPSEEK_API_KEY
```

## 完整流水线（一条龙）
```bash
# 阶段2：基于知识库+种子生成 → 去重
python -m src.generate --per_kb 8 --out data/generated/gen_v1.jsonl
python -m src.dedup    --in data/generated/gen_v1.jsonl --out data/generated/gen_v1.dedup.jsonl

# 阶段3：规则校验 → LLM 质检打分
python -m src.validate --in data/generated/gen_v1.dedup.jsonl --out data/generated/gen_v1.valid.jsonl
python -m src.judge    --in data/generated/gen_v1.valid.jsonl --out data/generated/gen_v1.scored.jsonl

# 阶段4：导出20%抽检 → 人工填 reports/review_done.csv → 回写发布 v1.0
python -m src.sample_review export --in data/generated/gen_v1.scored.jsonl --review reports/review_todo.csv
#   （人工填写 review_todo.csv 的 human_verdict/fixed_answer，另存为 review_done.csv）
python -m src.sample_review apply  --in data/generated/gen_v1.scored.jsonl --review reports/review_done.csv \
       --out data/eval_sets/eval_v1.0.jsonl

# 阶段6：对多个被测 Agent 实测打分
python -m src.run_eval --eval data/eval_sets/eval_v1.0.jsonl

# 阶段5：失效检测 → 增量更新出 v1.1
python -m src.detect_stale --results reports/eval_results.csv --out reports/stale_ids.txt
python -m src.update --eval data/eval_sets/eval_v1.0.jsonl --stale reports/stale_ids.txt \
       --badcase reports/badcases.jsonl --new_version v1.1
```

## 目录结构
```
config/        全局配置（模型、阈值、分布）
docs/          领域需求 / 任务规格 / 场景覆盖矩阵（阶段1交付物）
schema/        用例 JSON Schema（真值结构定义）
data/kb/       固定知识库快照（保证真值可复现）
data/seeds/    人工种子用例 + badcase 注入种子
data/eval_sets/ 各版本评测集 + CHANGELOG
prompts/       生成与评判 prompt 模板
src/           流水线脚本（见上）
reports/       质量报告 / 评测结果 / badcase
```

## 设计要点
- **真值可复现**：closed-book 范式，答案锁定在知识库快照中，不受时效性影响。
- **分层判分**：固定答案走本地精确/别名匹配，语义题与对抗题走 LLM-as-Judge。
- **抗刷爆**：对抗场景（虚假前提/不存在实体）天然难刷高分，配合失效检测自动重构。
