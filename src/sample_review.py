"""阶段4：分层抽样，导出人工复核清单（CSV）。
按 scenario 分层抽取约 20%，人工在 CSV 的 human_verdict/fixed_answer 列填写后，
再用 apply 模式回写到评测集。
用法：
    导出抽检：python -m src.sample_review export --in data/generated/gen_v1.scored.jsonl
    回写结果：python -m src.sample_review apply  --in data/generated/gen_v1.scored.jsonl \
              --review reports/review_done.csv --out data/eval_sets/eval_v1.0.jsonl
"""
import argparse
import os
import random
import pandas as pd
from collections import defaultdict
from src.common.llm_client import load_config
from src.common.io_utils import read_jsonl, write_jsonl


def stratified_sample(cases, ratio):
    by_scenario = defaultdict(list)
    for c in cases:
        by_scenario[c.get("scenario", "normal")].append(c)
    picked = []
    for _, group in by_scenario.items():
        k = max(1, round(len(group) * ratio))
        picked += random.sample(group, min(k, len(group)))
    return picked


def export(args, cfg):
    cases = read_jsonl(args.inp)
    sample = stratified_sample(cases, cfg["quality"]["manual_sample_ratio"])
    rows = [{
        "id": c["id"], "scenario": c.get("scenario"), "difficulty": c.get("difficulty"),
        "question": c["question"], "context": c.get("context", ""),
        "model_answer": c["ground_truth"]["answer"],
        "human_verdict": "",   # 人工填 keep / fix / reject
        "fixed_answer": "",    # 若 fix，填正确答案
    } for c in sample]
    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.review, index=False)
    print(f"已导出 {len(rows)} 条抽检清单 -> {args.review}（请人工填写 human_verdict/fixed_answer）")


def apply(args, cfg):
    cases = {c["id"]: c for c in read_jsonl(args.inp)}
    review = pd.read_csv(args.review).fillna("")
    fixed = rejected = 0
    for _, r in review.iterrows():
        cid, verdict = r["id"], str(r["human_verdict"]).strip().lower()
        if cid not in cases:
            continue
        if verdict == "reject":
            cases[cid]["metadata"]["review_status"] = "rejected"; rejected += 1
        elif verdict == "fix" and str(r["fixed_answer"]).strip():
            cases[cid]["ground_truth"]["answer"] = str(r["fixed_answer"]).strip()
            cases[cid]["metadata"]["review_status"] = "fixed"; fixed += 1
        else:
            cases[cid]["metadata"]["review_status"] = "passed"
    final = [c for c in cases.values() if c["metadata"].get("review_status") != "rejected"]
    write_jsonl(final, args.out)
    print(f"人工回写完成：修正 {fixed}，剔除 {rejected}，最终 {len(final)} 条 -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "apply"])
    ap.add_argument("--in", dest="inp", default="data/generated/gen_v1.scored.jsonl")
    ap.add_argument("--review", default="reports/review_done.csv")
    ap.add_argument("--out", default="data/eval_sets/eval_v1.0.jsonl")
    args = ap.parse_args()
    cfg = load_config()
    (export if args.mode == "export" else apply)(args, cfg)


if __name__ == "__main__":
    main()
