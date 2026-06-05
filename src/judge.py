"""阶段3：LLM-as-Judge 质量评分。
对每条用例做语义一致性 / 答案可判定性 / 难度标注合理性打分，
低于阈值标记 review_status=rejected，并产出质量报告（csv）。
用法：
    python -m src.judge --in data/generated/gen_v1.valid.jsonl --out data/generated/gen_v1.scored.jsonl
"""
import argparse
import json
import os
import pandas as pd
from src.common.llm_client import get_client, load_config
from src.common.io_utils import read_jsonl, write_jsonl

PROMPT = open("prompts/judge_quality.txt", encoding="utf-8").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/generated/gen_v1.valid.jsonl")
    ap.add_argument("--out", default="data/generated/gen_v1.scored.jsonl")
    ap.add_argument("--report", default="reports/quality_report.csv")
    args = ap.parse_args()

    cfg = load_config()
    judge = get_client("judge", cfg)
    min_score = cfg["quality"]["min_quality_score"]

    cases, rows = read_jsonl(args.inp), []
    for c in cases:
        try:
            r = judge.ask_json(PROMPT.format(case_json=json.dumps(c, ensure_ascii=False)))
        except Exception as e:
            r = {"overall": 0, "verdict": "reject", "reason": f"judge_error:{e}"}
        score = float(r.get("overall", 0))
        c.setdefault("metadata", {})["quality_score"] = score
        verdict = r.get("verdict", "reject")
        if verdict == "reject" or score < min_score:
            c["metadata"]["review_status"] = "rejected"
        else:
            c["metadata"]["review_status"] = "unreviewed"
        rows.append({"id": c["id"], "overall": score, "verdict": verdict,
                     "reason": r.get("reason", ""), "status": c["metadata"]["review_status"]})

    kept = [c for c in cases if c["metadata"]["review_status"] != "rejected"]
    write_jsonl(kept, args.out)
    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.report, index=False)
    print(f"LLM 质检：保留 {len(kept)}/{len(cases)} 条 -> {args.out}")
    print(f"质量报告 -> {args.report}")


if __name__ == "__main__":
    main()
