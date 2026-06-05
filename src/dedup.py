"""阶段2：去重与多样性过滤。
基于 question 文本相似度去重；并打印任务类型/难度/场景分布。
用法：
    python -m src.dedup --in data/generated/gen_v1.jsonl --out data/generated/gen_v1.dedup.jsonl
"""
import argparse
from collections import Counter
from rapidfuzz import fuzz
from src.common.io_utils import read_jsonl, write_jsonl
from src.common.llm_client import load_config


def dedup(cases, threshold):
    kept, questions = [], []
    for c in cases:
        q = c["question"]
        if any(fuzz.token_set_ratio(q, prev) / 100.0 >= threshold for prev in questions):
            continue
        kept.append(c)
        questions.append(q)
    return kept


def report_distribution(cases, title):
    print(f"\n=== {title}（共 {len(cases)} 条）===")
    for field in ("task_type", "difficulty", "scenario"):
        dist = Counter(c.get(field) for c in cases)
        print(f"{field}: {dict(dist)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/generated/gen_v1.jsonl")
    ap.add_argument("--out", default="data/generated/gen_v1.dedup.jsonl")
    args = ap.parse_args()
    cfg = load_config()
    th = cfg["quality"]["dedup_threshold"]

    cases = read_jsonl(args.inp)
    report_distribution(cases, "去重前")
    kept = dedup(cases, th)
    report_distribution(kept, "去重后")
    write_jsonl(kept, args.out)
    print(f"\n去除重复 {len(cases) - len(kept)} 条 -> {args.out}")


if __name__ == "__main__":
    main()
