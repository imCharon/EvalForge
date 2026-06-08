"""阶段6：用评测集对所有被测 Agent 实测打分。
对每条用例：取被测模型回答 -> 按 judge_method 判分 -> 汇总准确率。
产出：每条 (case_id, model, correct) 明细 + 汇总报告 + badcase 列表。
用法：
    python -m src.run_eval --eval data/eval_sets/eval_v1.0.jsonl --out reports/eval_results.csv
"""
import argparse
import json
import os
import re
import pandas as pd
from rapidfuzz import fuzz
from src.common.llm_client import get_client, get_target_clients, load_config
from src.common.io_utils import read_jsonl

JUDGE_PROMPT = open("prompts/judge_answer.txt", encoding="utf-8").read()

ANSWER_SYS = ("你是一个知识检索助手。仅根据题目（及给定的上下文）作答，"
              "答案要直接、简洁。如果信息不足或问题包含错误前提，请明确说明'无法确定'并指出原因，不要编造。")


def build_question(case, eval_mode):
    if eval_mode == "closed_book" and case.get("context"):
        return f"已知信息：{case['context']}\n\n问题：{case['question']}"
    return case["question"]


def judge_local(pred, case):
    """无需调用 LLM 的本地判分（exact/alias/numeric）。返回 True/False/None(None=需 LLM 判)。"""
    gt = case["ground_truth"]
    method = gt["judge_method"]
    answer = gt["answer"].strip()
    aliases = [answer] + gt.get("answer_aliases", [])
    p = pred.strip()
    if method == "exact_match":
        return any(a.strip() == p for a in aliases)
    if method == "alias_match":
        return any(a.strip() and a.strip() in p for a in aliases)
    if method == "numeric_tolerance":
        import re
        nums = re.findall(r"-?\d+\.?\d*", p)
        try:
            target = float(re.findall(r"-?\d+\.?\d*", answer)[0])
            tol = gt.get("tolerance", 0.01)
            return any(abs(float(n) - target) <= abs(target) * tol for n in nums)
        except (IndexError, ValueError):
            return False
    return None  # llm_judge / unanswerable_check 交给 LLM


def _extract_version(eval_path):
    """从 eval 路径提取版本号，如 eval_v1.0.jsonl → v1.0"""
    m = re.search(r'eval_(v[\d.]+)\.jsonl', eval_path)
    return m.group(1) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/eval_sets/eval_v1.0.jsonl")
    ap.add_argument("--out", default=None, help="默认 reports/eval_results_{version}.csv")
    ap.add_argument("--summary", default=None, help="默认 reports/eval_summary_{version}.csv")
    ap.add_argument("--badcase", default=None, help="默认 reports/badcases_{version}.jsonl")
    args = ap.parse_args()

    # 自动从 eval 路径提取版本号，输出文件自动带版本前缀
    version = _extract_version(args.eval)
    if version:
        args.out = args.out or f"reports/eval_results_{version}.csv"
        args.summary = args.summary or f"reports/eval_summary_{version}.csv"
        args.badcase = args.badcase or f"reports/badcases_{version}.jsonl"
    else:
        args.out = args.out or "reports/eval_results.csv"
        args.summary = args.summary or "reports/eval_summary.csv"
        args.badcase = args.badcase or "reports/badcases.jsonl"

    cfg = load_config()
    eval_mode = cfg["eval_mode"]
    judge = get_client("judge", cfg)
    targets = get_target_clients(cfg)
    cases = read_jsonl(args.eval)

    rows, badcases = [], []
    for case in cases:
        q = build_question(case, eval_mode)
        for t in targets:
            try:
                pred = t.ask(q, system=ANSWER_SYS, temperature=0.0)
            except Exception as e:
                pred = f"[ERROR]{e}"
            local = judge_local(pred, case)
            if local is None:
                try:
                    r = judge.ask_json(JUDGE_PROMPT.format(
                        question=case["question"], answer=case["ground_truth"]["answer"],
                        aliases=case["ground_truth"].get("answer_aliases", []),
                        answer_type=case["ground_truth"]["answer_type"], prediction=pred))
                    correct = bool(r.get("correct", False))
                except Exception:
                    correct = False
            else:
                correct = local
            rows.append({"id": case["id"], "model": t.name, "scenario": case.get("scenario"),
                         "difficulty": case.get("difficulty"), "correct": int(correct)})
            if not correct:
                badcases.append({**case, "_model": t.name, "_prediction": pred})

    df = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    df.to_csv(args.out, index=False)

    # 汇总：每个模型 总体/分场景/分难度 准确率
    summary = []
    for model, g in df.groupby("model"):
        summary.append({"model": model, "dim": "overall", "key": "all", "acc": g["correct"].mean(), "n": len(g)})
        for dim in ("scenario", "difficulty"):
            for key, gg in g.groupby(dim):
                summary.append({"model": model, "dim": dim, "key": key, "acc": gg["correct"].mean(), "n": len(gg)})
    pd.DataFrame(summary).to_csv(args.summary, index=False)

    with open(args.badcase, "w", encoding="utf-8") as f:
        for b in badcases:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")

    print(f"评测完成：{len(cases)} 题 × {len(targets)} 模型")
    print(f"明细 -> {args.out}\n汇总 -> {args.summary}\nbadcase({len(badcases)}) -> {args.badcase}")
    print("\n各模型总体准确率：")
    print(df.groupby("model")["correct"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
