"""阶段2：基于知识库 + 种子，调用 LLM 批量生成评测用例。
用法：
    python -m src.generate --per_kb 8 --out data/generated/gen_v1.jsonl
"""
import argparse
import json
import random
from src.common.llm_client import get_client, load_config
from src.common.io_utils import read_jsonl, write_jsonl, load_validator, validate_case

PROMPT = open("prompts/generate_from_kb.txt", encoding="utf-8").read()


def make_id(idx):
    return f"kr-{idx:04d}"


def build_seed_examples(seeds, k=3):
    sample = random.sample(seeds, min(k, len(seeds)))
    return "\n".join(json.dumps(s, ensure_ascii=False) for s in sample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="data/kb/kb.jsonl")
    ap.add_argument("--seeds", default="data/seeds/seeds.jsonl")
    ap.add_argument("--per_kb", type=int, default=8)
    ap.add_argument("--out", default="data/generated/gen_v1.jsonl")
    ap.add_argument("--start_idx", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config()
    gen = get_client("generator", cfg)
    kb = read_jsonl(args.kb)
    seeds = read_jsonl(args.seeds)
    validator = load_validator()

    out, idx = [], args.start_idx
    for entry in kb:
        prompt = PROMPT.format(
            kb_title=entry["title"], kb_content=entry["content"],
            kb_id=entry["kb_id"], n=args.per_kb,
            seed_examples=build_seed_examples(seeds),
        )
        try:
            data = gen.ask_json(prompt)
            cases = data.get("cases", [])
        except Exception as e:
            print(f"[WARN] kb={entry['kb_id']} 生成失败: {e}")
            continue

        for c in cases:
            # 确保 id 始终在最前面，且不会被 LLM 返回的 id（如有）覆盖
            c.pop("id", None)
            c = {"id": make_id(idx), **c}
            c["domain"] = "knowledge_retrieval"
            c.setdefault("metadata", {}).setdefault("source", entry["kb_id"])
            c["metadata"]["created_by"] = "llm_generated"
            c["metadata"].setdefault("version_added", "v1.0")
            c["metadata"]["review_status"] = "unreviewed"
            errs = validate_case(c, validator)
            if errs:
                print(f"[SKIP] {c['id']} schema 不合规: {errs[:2]}")
                continue
            out.append(c)
            idx += 1
        print(f"[OK] kb={entry['kb_id']} 产出 {len(cases)} 条")

    write_jsonl(out, args.out)
    print(f"\n共生成 {len(out)} 条合规用例 -> {args.out}")


if __name__ == "__main__":
    main()
