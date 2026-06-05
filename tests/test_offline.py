"""离线单元测试（不需要 API key）：跑 pytest 或直接 python -m tests.test_offline"""
import json
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def test_seeds_schema():
    schema = json.load(open("schema/testcase.schema.json", encoding="utf-8"))
    req = set(schema["required"])
    tt = set(schema["properties"]["task_type"]["enum"])
    sc = set(schema["properties"]["scenario"]["enum"])
    seeds = [json.loads(l) for l in open("data/seeds/seeds.jsonl", encoding="utf-8") if l.strip()]
    assert len(seeds) >= 20
    for s in seeds:
        assert req.issubset(s.keys()), f"{s.get('id')} 缺字段"
        assert s["task_type"] in tt
        assert s["scenario"] in sc
        assert s["ground_truth"]["answer"].strip()


def test_local_judge():
    from src.run_eval import judge_local
    case = {"ground_truth": {"answer": "网络层", "answer_aliases": ["第三层"],
                             "answer_type": "enum", "judge_method": "alias_match"}}
    assert judge_local("IP 工作在网络层", case) is True
    assert judge_local("传输层", case) is False


if __name__ == "__main__":
    test_seeds_schema()
    print("test_seeds_schema OK")
    print("（test_local_judge 需要 rapidfuzz，安装依赖后运行 pytest）")
