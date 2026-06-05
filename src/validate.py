"""阶段3：规则校验器。
检查：schema 合规、字段非空、答案可判定性的基本规则、对抗题与 unanswerable 的一致性。
输出：通过的用例 + 一份规则质检报告（标记每条问题）。
用法：
    python -m src.validate --in data/generated/gen_v1.dedup.jsonl --out data/generated/gen_v1.valid.jsonl
"""
import argparse
from src.common.io_utils import read_jsonl, write_jsonl, load_validator, validate_case


def rule_check(c):
    """返回该用例违反的规则列表（空=通过）。"""
    issues = []
    gt = c.get("ground_truth", {})
    # 1) schema
    issues += [f"schema:{m}" for m in validate_case(c)]
    # 2) 关键字段非空
    if not c.get("question", "").strip():
        issues.append("empty_question")
    if not gt.get("answer", "").strip():
        issues.append("empty_answer")
    # 3) closed_book 模式下应有 context（这里只警告，不强制）
    if not c.get("context", "").strip():
        issues.append("missing_context(warn)")
    # 4) 对抗/不可答一致性
    if gt.get("answer_type") == "unanswerable" and gt.get("judge_method") != "unanswerable_check":
        issues.append("unanswerable_needs_unanswerable_check")
    if c.get("scenario") == "adversarial" and gt.get("answer_type") != "unanswerable" \
            and gt.get("judge_method") not in ("llm_judge",):
        issues.append("adversarial_should_use_llm_judge_or_unanswerable")
    # 5) alias_match 答案过长（>30 字）通常不适合精确匹配
    if gt.get("judge_method") == "alias_match" and len(gt.get("answer", "")) > 30:
        issues.append("alias_match_answer_too_long")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/generated/gen_v1.dedup.jsonl")
    ap.add_argument("--out", default="data/generated/gen_v1.valid.jsonl")
    ap.add_argument("--report", default="reports/rule_report.txt")
    args = ap.parse_args()
    load_validator()  # 预热

    cases = read_jsonl(args.inp)
    passed, lines = [], []
    fatal_tags = ("schema:", "empty_question", "empty_answer", "unanswerable_needs", "adversarial_should")
    for c in cases:
        issues = rule_check(c)
        fatal = [i for i in issues if i.startswith(fatal_tags)]
        status = "FAIL" if fatal else "PASS"
        lines.append(f"{c['id']}\t{status}\t{issues}")
        if not fatal:
            passed.append(c)

    write_jsonl(passed, args.out)
    import os
    os.makedirs("reports", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"规则校验：{len(passed)}/{len(cases)} 通过 -> {args.out}")
    print(f"规则报告 -> {args.report}")


if __name__ == "__main__":
    main()
