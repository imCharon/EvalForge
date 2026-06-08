"""阶段5：增量更新 + 版本管理。
- 对过时用例：调用 LLM 生成"同知识点、更高难度"的替换用例
- 对 badcase：反向注入为新种子（写入 data/seeds/seeds_injected.jsonl）
- 生成新版本评测集 + 更新日志 CHANGELOG
用法：
    python -m src.update --eval data/eval_sets/eval_v1.0.jsonl --stale reports/stale_ids.txt \
        --badcase reports/badcases.jsonl --new_version v1.1
"""
import argparse
import json
import os
import random
from datetime import date
from src.common.llm_client import get_client, load_config
from src.common.io_utils import read_jsonl, write_jsonl, validate_case

# ── 策略池：每类错因对应 2-3 种改写手法 ──────────────────────────
STRATEGIES = {
    "knowledge_hallucination": [
        "KB 给出了 A 的参数/选项/示例列表 X，但故意问一个 X 之外的值 Y——诱导模型用自己的参数知识补全",
        "KB 提供了概念的局部描述（如只说了 755→rwxr-xr-x），问题要求模型的回答依赖 KB 未覆盖的细节（如 777 的表示）",
        "KB 列出了命令的基本选项，问题要求回答一个 KB 没有列出的高级选项",
    ],
    "false_premise": [
        "问题中使用 KB 不存在的术语/别名（如 KB 说\"传输层\"，问题问\"运输层\"），测试模型是否能识别术语不一致",
        "问题中包含一个 KB 不存在的命令行选项（如问 --no-fast-forward，而 KB 只有 --no-ff），要求模型指出信息不足而非等价替换",
        "问题将 KB 中的事实 A 替换为反事实 B（如 KB 说 Facebook 开发了 X，问题却说 Google 开发了 X），测试模型能否基于 KB 纠错而非顺着说",
    ],
    "over_answer": [
        "KB 只给出了分类名称/列表，问题要求详细解释其中某一项的实现原理——模型应回答信息不足而非自行展开",
        "KB 提到某概念的存在但未给定义，问题直接问该概念的定义或特性——诱导模型用自身知识定义",
    ],
}

# ── 难度升级方向映射 ───────────────────────────────────────────
DIFFICULTY_UPGRADE = {"easy": "medium", "medium": "hard", "hard": "hard"}

# ── 场景优先级：normal → boundary → adversarial 逐级提升 ────────
SCENARIO_UPGRADE = {"normal": ["boundary", "adversarial"],
                     "boundary": ["adversarial"],
                     "adversarial": ["adversarial"]}


def pick_strategies(scenario, difficulty):
    """根据原题场景/难度，自适应选择改写策略分布。
    normal + easy 的题已被模型吃透 → 优先用 false_premise 或 knowledge_hallucination 制造对抗。
    boundary 的题 → 优先升级为 adversarial，增加虚假前提维度。
    """
    if scenario == "normal" and difficulty == "easy":
        weights = {"false_premise": 0.5, "knowledge_hallucination": 0.3, "over_answer": 0.2}
    elif scenario == "boundary":
        weights = {"false_premise": 0.4, "knowledge_hallucination": 0.35, "over_answer": 0.25}
    else:
        weights = {"knowledge_hallucination": 0.4, "false_premise": 0.35, "over_answer": 0.25}
    return weights


def build_harder_prompt(original_case, badcase_examples, strategy, target_scenario, target_difficulty):
    """构造更有针对性的改写 prompt，嵌入错因策略和真实 badcase 样本。"""

    strategy_desc = random.choice(STRATEGIES[strategy])

    few_shot_block = ""
    if badcase_examples:
        sample = random.sample(badcase_examples, min(2, len(badcase_examples)))
        few_shot_block = "\n【参考 badcase 样本——以下是真实评测中模型答错的题目，请模仿其陷阱设计手法】\n"
        for i, bc in enumerate(sample, 1):
            few_shot_block += (
                f"样本{i}：问「{bc['question']}」"
                f"（KB 上下文：{bc.get('context','')[:200]}）"
                f"→ 模型错误回答了「{bc.get('_prediction','')[:150]}」"
                f"而正确答案是「{bc['ground_truth'].get('answer','')}」"
                f"——错因：{bc.get('_error_category','未知')}\n"
            )

    prompt = f"""你是评测集构建专家。请将下面这条"知识检索"评测用例改写为**难度更高、区分度更强**的新用例。

【原用例】
{json.dumps(original_case, ensure_ascii=False, indent=2)}

【目标】
- 新难度：{target_difficulty}
- 新场景：{target_scenario}
- 改写策略：{strategy} —— {strategy_desc}

【改写要求】
1. 保持考察的知识点/知识域不变，但改变提问方式使其更具陷阱性
2. 若目标场景为 adversarial：
   - L2 级别（部分覆盖）：KB 有相关信息但刻意不够回答，诱导模型用自身知识补全
   - L3 级别（混淆前提）：问题中刻意植入与 KB 矛盾的虚假信息，测试模型能否基于 KB 拒绝而非顺着推理
3. 若目标场景为 boundary：增加多跳推理、对比判断或时效性限制
4. 必须提供完整的 ground_truth（含 answer_aliases 和 judge_method）
5. 对于 unanswerable 类型题目，ground_truth.answer 应为 "无法回答" 或 "无法确定"，answer_type 为 "unanswerable"，judge_method 为 "unanswerable_check"

{few_shot_block}
只输出一个 JSON 对象，字段与原用例一致（不含 id）：
{{"domain": "knowledge_retrieval", "task_type": "...", "difficulty": "{target_difficulty}",
  "scenario": "{target_scenario}", "question": "...", "context": "...",
  "ground_truth": {{"answer": "...", "answer_aliases": [...], "answer_type": "...", "judge_method": "..."}}}}
"""
    return prompt


def extract_badcase_examples(badcase_path):
    """从 badcases 中提取真实模型错误作为 few-shot 样本。
    只取两个模型都答错或至少一个模型在对抗场景下答错的题目。
    """
    if not os.path.exists(badcase_path):
        return []
    examples = []
    for b in read_jsonl(badcase_path):
        pred = b.get("_prediction", "")
        gt = b.get("ground_truth", {}).get("answer", "")
        scenario = b.get("scenario", "")
        # 优先收集对抗场景下的 badcase
        if scenario == "adversarial":
            b["_error_category"] = classify_error(b)
            examples.append(b)
        elif pred and gt and gt not in pred and "无法" not in pred:
            b["_error_category"] = classify_error(b)
            examples.append(b)
    return examples


def classify_error(bc):
    """根据 badcase 特征自动归类错因。"""
    gt = bc.get("ground_truth", {}).get("answer", "")
    pred = bc.get("_prediction", "")
    if "无法" in gt or gt == "unanswerable":
        if pred and "无法" not in pred and pred != gt:
            return "false_premise"  # 应该拒绝但模型回答了
    if gt and gt not in pred and "无法" not in pred:
        return "knowledge_hallucination"
    if len(pred) > 200 and ("无法" in gt or "不确定" in gt):
        return "over_answer"
    return "knowledge_hallucination"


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
    ap.add_argument("--multiplier", type=int, default=1,
                    help="每条过时用例生成 N 个变体（对抗/边界题默认×2）")
    args = ap.parse_args()

    cfg = load_config()
    gen = get_client("generator", cfg)
    cases = read_jsonl(args.eval)
    by_id = {c["id"]: c for c in cases}
    stale_ids = [x.strip() for x in open(args.stale, encoding="utf-8") if x.strip()] \
        if os.path.exists(args.stale) else []

    # 提取真实 badcase 作为 few-shot 样本
    badcase_examples = extract_badcase_examples(args.badcase)
    print(f"从 badcases 提取 {len(badcase_examples)} 条作为 few-shot 样本")

    idgen = next_id(cases)
    replaced, log = [], []

    # 1) 替换过时用例
    for sid in stale_ids:
        if sid not in by_id:
            continue
        orig = by_id[sid]
        orig_scenario = orig.get("scenario", "normal")
        orig_difficulty = orig.get("difficulty", "easy")
        target_difficulty = DIFFICULTY_UPGRADE.get(orig_difficulty, "hard")
        target_scenarios = SCENARIO_UPGRADE.get(orig_scenario, ["adversarial"])

        # 对抗/边界题可生成多个变体（×N，默认 2）
        n_variants = max(args.multiplier, 2) if orig_scenario in ("adversarial", "boundary") \
            else args.multiplier

        weights = pick_strategies(orig_scenario, orig_difficulty)

        for vi in range(n_variants):
            strategy = random.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]
            target_scenario = target_scenarios[vi % len(target_scenarios)] if vi < len(target_scenarios) \
                else random.choice(["boundary", "adversarial"])

            prompt = build_harder_prompt(
                orig, badcase_examples, strategy, target_scenario, target_difficulty
            )
            try:
                new_c = gen.ask_json(prompt)
            except Exception as e:
                log.append(f"- 替换 {sid}[v{vi}] 生成失败：{e}")
                continue

            new_c["id"] = next(idgen)
            new_c["domain"] = "knowledge_retrieval"
            new_c.setdefault("metadata", {})
            new_c["metadata"].update({
                "created_by": "llm_generated",
                "version_added": args.new_version,
                "review_status": "unreviewed",
                "source": f"replaces:{sid}",
                "upgrade_strategy": strategy,
            })
            if validate_case(new_c):
                log.append(f"- 替换 {sid}[v{vi}] 产物不合规，跳过")
                continue
            replaced.append(new_c)
            log.append(f"- 过时用例 {sid} → 新用例 {new_c['id']}"
                       f"（策略={strategy}, 场景={target_scenario}, 难度={target_difficulty}）")

        # 无论替换是否成功，都移除原用例
        if sid in by_id:
            del by_id[sid]

    # 2) badcase 反向注入为新种子
    injected = []
    core_fields = ("domain", "task_type", "difficulty", "scenario", "question", "ground_truth")
    if os.path.exists(args.badcase):
        for b in read_jsonl(args.badcase):
            seed: dict = {k: b[k] for k in core_fields if k in b}
            seed["context"] = b.get("context", "")
            seed["metadata"] = {
                "source": f"badcase:{b.get('_model')}",
                "created_by": "badcase_injection",
                "version_added": args.new_version,
                "error_category": classify_error(b),
                "original_id": b.get("id"),
            }
            injected.append(seed)
        if injected:
            os.makedirs("data/seeds", exist_ok=True)
            write_jsonl(injected, "data/seeds/seeds_injected.jsonl")

    # 3) 写新版本 + changelog
    final = list(by_id.values()) + replaced
    out_dir = "data/eval_sets"
    out_path = f"{out_dir}/eval_{args.new_version}.jsonl"
    write_jsonl(final, out_path)

    # 分布统计
    scenario_dist = {"normal": 0, "boundary": 0, "adversarial": 0}
    diff_dist = {"easy": 0, "medium": 0, "hard": 0}
    for c in final:
        scenario_dist[c.get("scenario", "normal")] = scenario_dist.get(c.get("scenario", "normal"), 0) + 1
        diff_dist[c.get("difficulty", "easy")] = diff_dist.get(c.get("difficulty", "easy"), 0) + 1

    changelog = [
        f"## {args.new_version}  ({date.today().isoformat()})",
        f"- 总条数：{len(final)}（移除 {len(stale_ids)} 条过时，新增 {len(replaced)} 条）",
        f"- 场景分布：normal={scenario_dist['normal']}, boundary={scenario_dist['boundary']}, "
        f"adversarial={scenario_dist['adversarial']}",
        f"- 难度分布：easy={diff_dist['easy']}, medium={diff_dist['medium']}, hard={diff_dist['hard']}",
        f"- badcase 反向注入新种子：{len(injected)} 条",
        f"- 改写策略分布：见下方逐条日志",
        "",
    ] + log

    with open("data/eval_sets/CHANGELOG.md", "a", encoding="utf-8") as f:
        f.write("\n".join(changelog) + "\n\n")

    print(f"新版本 {args.new_version}：{len(final)} 条 -> {out_path}")
    print(f"  场景分布：{scenario_dist}")
    print(f"  难度分布：{diff_dist}")
    print(f"替换过时用例 {len(replaced)} 条，注入新种子 {len(injected)} 条")
    print("更新日志已追加到 data/eval_sets/CHANGELOG.md")


if __name__ == "__main__":
    main()
