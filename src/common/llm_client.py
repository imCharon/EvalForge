"""统一的 LLM 客户端：OpenAI 兼容协议，OpenAI / DeepSeek 共用。
被生成器、评判器、被测 Agent 三类调用复用。
"""
import os
import json
import yaml
from openai import OpenAI
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LLMClient:
    """根据配置里的一段 provider/target 描述构造一个可调用客户端。"""

    def __init__(self, spec: dict):
        api_key = os.environ.get(spec["env_key"])
        if not api_key:
            raise RuntimeError(
                f"环境变量 {spec['env_key']} 未设置，请在 .env 中填写。"
            )
        self.client = OpenAI(api_key=api_key, base_url=spec["base_url"])
        self.model = spec["model"]
        self.temperature = spec.get("temperature", 0.0)
        self.name = spec.get("name", spec["model"])

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30))
    def chat(self, messages, temperature=None, json_mode=False):
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content

    def ask(self, prompt, system=None, **kw):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return self.chat(msgs, **kw)

    def ask_json(self, prompt, system=None, **kw):
        """要求模型只返回 JSON，自动剥离 ```json 围栏并解析。"""
        raw = self.ask(prompt, system=system, json_mode=True, **kw)
        cleaned = raw.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[len("```json"):]
        elif cleaned.startswith("```"):
            cleaned = cleaned[len("```"):]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-len("```")]
        cleaned = cleaned.strip()
        return json.loads(cleaned)


def get_client(role: str, config=None):
    """role: 'generator' | 'judge' （来自 config.providers）"""
    config = config or load_config()
    return LLMClient(config["providers"][role])


def get_target_clients(config=None):
    """返回所有被测 Agent 的客户端列表。"""
    config = config or load_config()
    return [LLMClient(t) for t in config["targets"]]
