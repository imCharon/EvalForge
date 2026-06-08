"""阶段5：失效用例检测器。
- 单条失效：某条用例在所有被测模型上准确率 > stale_accuracy(默认0.9) -> 标记过时
- 整体衰退：所有模型总体准确率 > degradation_accuracy -> 触发整体重构告警
输入为 run_eval 产出的明细 csv。
用法：
    python -m src.detect_stale --results reports/eval_results.csv --out reports/stale_ids.txt
"""
import argparse
import pandas as pd
from src.common.llm_client import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="reports/eval_results.csv")
    ap.add_argument("--out", default="reports/stale_ids.txt")
    args = ap.parse_args()
    cfg = load_config()["staleness"]

    df = pd.read_csv(args.results)
    # 单条：在所有模型上的平均准确率
    per_case = df.groupby("id")["correct"].mean()
    stale = per_case[per_case > cfg["stale_accuracy"]].index.tolist()

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(stale))

    overall = df["correct"].mean()
    print(f"过时用例（acc>{cfg['stale_accuracy']}）：{len(stale)} 条 -> {args.out}")
    print(f"评测集整体准确率：{overall:.3f}")
    if overall > cfg["degradation_accuracy"]:
        print(f"[WARN] 整体准确率 > {cfg['degradation_accuracy']}，区分度不足，建议触发整体重构！")
    else:
        print("[OK] 评测集区分度正常。")


if __name__ == "__main__":
    main()
