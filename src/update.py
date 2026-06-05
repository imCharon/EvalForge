"""阶段5：增量更新 + 版本管理。
- 对过时用例：调用 LLM 生成"同语义、更高难度"的替换用例
- 对 badcase：反向注入为新种子（写入 data/seeds/seeds_injected.jsonl）
- 生成新版本评测集 + 更新日志 CHANGELOG
用法：
    python -m src.update --eval data/eval_sets/eval_v1.0.jsonl --stale reports/stale_ids.txt \
        --badcase reports/badcases.jsonl --new_version v1.1
"""
import argparse
import json
import os
from datetime import date
from src.common.llm_client import get_client, load_config
from src.common.io_utils import read_jsonl, write_jsonl, validate_case

HARDER_PROMPT = """请将下面这条"知识检索"评测用例改写为**语义相近但更难**的新用例：
保持考察的知识点不变，但提高难度（如增加多跳、增加干扰信息、改为边界/对抗表述）。
原用例：{case_json}
只输出一个 JSON 对象，字段与原用例一致（不含 id），并将 difficulty 提升一档、可酌情把 scenario 调为 boundary/adversarial。"""


def next_id(existing):
    nums = [int(c["id"].split("-")[1]) for c in existing]
    n = (max(nums) + 1) if nums else 1
    while True:
        yield f"kr-{n:04d}"; n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/eval_sets/eval_v1.0.jsonl")
    ap.add_argument("--stale", default="reports/stale_ids.txt")
    ap.add_argument("--badcase", default="reports/badcases.jsonl")
    ap.add_argument("--new_version", default="v1.1")
    args = ap.parse_args()

    cfg = load_config()
    gen = get_client("generator", cfg)
    cases = read_jsonl(args.eval)
    by_id = {c["id"]: c for c in cases}
    stale_ids = [x.strip() for x in open(args.stale, encoding="utf-8") if x.strip()] \
        if os.path.exists(args.stale) else []

    idgen = next_id(cases)
    replaced, log = [], []

    # 1) 替换过时用例
    for sid in stale_ids:
        if sid not in by_id:
            continue
        try:
            new_c = gen.ask_json(HARDER_PROMPT.format(case_json=json.dumps(by_id[sid], ensure_ascii=False)))
        except Exception as e:
            log.append(f"- 替换 {sid} 失败：{e}"); continue
        new_c["id"] = next(idgen)
        new_c["domain"] = "knowledge_retrieval"
        new_c.setdefault("metadata", {})
        new_c["metadata"].update({"created_by": "llm_generated", "version_added": args.new_version,
                                  "review_status": "unreviewed", "source": f"replaces:{sid}"})
        if validate_case(new_c):
            log.append(f"- 替换 {sid} 产物不合规，跳过"); continue
        del by_id[sid]
        replaced.append(new_c)
        log.append(f"- 过时用例 {sid} -> 新用例 {new_c['id']}（难度提升）")

    # 2) badcase 反向注入为新种子
    injected = []
    if os.path.exists(args.badcase):
        for b in read_jsonl(args.badcase):
            seed = {k: b[k] for k in ("domain", "task_type", "difficulty", "scenario",
                                      "question", "ground_truth") if k in b}
            seed["context"] = b.get("context", "")
            seed["metadata"] = {"source": f"badcase:{b.get('_model')}", "created_by": "badcase_injection",
                                "version_added": args.new_version}
            injected.append(seed)
        if injected:
            os.makedirs("data/seeds", exist_ok=True)
            write_jsonl(injected, "data/seeds/seeds_injected.jsonl")

    # 3) 写新版本 + changelog
    final = list(by_id.values()) + replaced
    out_dir = f"data/eval_sets"
    out_path = f"{out_dir}/eval_{args.new_version}.jsonl"
    write_jsonl(final, out_path)

    changelog = [f"## {args.new_version}  ({date.today().isoformat()})",
                 f"- 总条数：{len(final)}（替换 {len(replaced)} 条过时用例）",
                 f"- badcase 反向注入新种子：{len(injected)} 条", ""] + log
    with open("data/eval_sets/CHANGELOG.md", "a", encoding="utf-8") as f:
        f.write("\n".join(changelog) + "\n\n")

    print(f"新版本 {args.new_version}：{len(final)} 条 -> {out_path}")
    print(f"替换过时用例 {len(replaced)}，注入新种子 {len(injected)}")
    print("更新日志已追加到 data/eval_sets/CHANGELOG.md")


if __name__ == "__main__":
    main()
