"""JSONL 读写 + schema 校验工具。"""
import json
import os
from jsonschema import Draft7Validator

SCHEMA_PATH = "schema/testcase.schema.json"


def read_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def write_jsonl(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_validator(schema_path=SCHEMA_PATH):
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return Draft7Validator(schema)


def validate_case(case, validator=None):
    """返回错误信息列表，空列表表示通过 schema 校验。"""
    validator = validator or load_validator()
    return [e.message for e in validator.iter_errors(case)]
