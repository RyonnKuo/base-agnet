"""大模型臂的兩條呼叫路徑（僅供帶前綴的模型名使用；8B 既有路徑不經過這裡）。

  api:<model>       實驗室閘道 8317 (OpenAI 相容, langchain-openai)
  lab11434:<model>  實驗室伺服器 Ollama 11434 (原始 HTTP /api/chat)

lab11434 不用 langchain 的原因: langchain-community 的 ChatOllama 沒有 think 通道;
langchain-ollama 能送 think=false, 但同時丟棄 message.thinking, 事後無法查核伺服器
是否照做。這裡送出的 payload 與現行 ChatOllama 相同 (messages/model/options), 只多
頂層 think=false。
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

API_BASE_URL = "http://192.168.1.18:8317/v1"
LAB_OLLAMA_URL = "http://192.168.1.18:11434"
TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 8192
BACKOFF_RETRIES = 5
BACKOFF_BASE_SECONDS = 30
ROUTE_PREFIXES = {"api:": "api", "lab11434:": "lab11434"}

_THINK_BLOCK = re.compile(r"<(think|thinking|thought)>.*?</\1>", re.I | re.S)
_THINK_TAG = re.compile(r"<\|?/?\s*(?:think|thinking|thought)\b[^>]*>?", re.I)


class BackoffExhausted(RuntimeError):
    """429/5xx 重試用盡: 整個批次停下, 該場不寫 checkpoint。"""


@dataclass
class Reply:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None  # None = 該路徑不回報
    thinking_chars: int | None = None   # None = 該路徑拿不到思考欄位
    backoff_retries: int = 0


def route_of(model: str) -> str | None:
    return next((route for prefix, route in ROUTE_PREFIXES.items() if model.startswith(prefix)), None)


def bare_name(model: str) -> str:
    """只去掉路徑前綴; glm-5.4:cloud 本身的冒號保留。"""
    return next((model[len(p):] for p in ROUTE_PREFIXES if model.startswith(p)), model)


def strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK.sub("", text).strip()


def has_think_residue(text: str) -> bool:
    return bool(_THINK_TAG.search(text))


def remove_think_tags(text: str) -> str:
    return _THINK_TAG.sub("", text).strip()


def _status_of(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def with_backoff(call: Callable[[], Any], label: str) -> tuple[Any, int]:
    for retry in range(BACKOFF_RETRIES + 1):
        try:
            return call(), retry
        except Exception as exc:
            status = _status_of(exc)
            if status is None or not (status == 429 or 500 <= status < 600):
                raise
            if retry == BACKOFF_RETRIES:
                raise BackoffExhausted(f"{label}: HTTP {status} after {retry} retries") from exc
            wait = BACKOFF_BASE_SECONDS * 2 ** retry
            print(f"[experiment] backoff {label} HTTP {status} "
                  f"retry={retry + 1}/{BACKOFF_RETRIES} wait={wait}s", flush=True)
            time.sleep(wait)


class LabOllamaLLM:
    route = "lab11434"
    thinking_mode = json.dumps({"think": False})

    def __init__(self, model: str, timeout: int) -> None:
        self.model = bare_name(model)
        self.timeout = timeout

    def payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": TEMPERATURE, "num_predict": MAX_OUTPUT_TOKENS},
            "think": False,
            "stream": False,
        }

    def invoke(self, prompt: str) -> Reply:
        def post() -> dict[str, Any]:
            response = requests.post(
                f"{LAB_OLLAMA_URL}/api/chat", json=self.payload(prompt), timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()

        data, retries = with_backoff(post, self.model)
        message = data.get("message", {})
        return Reply(
            content=message.get("content") or "",  # message.thinking 不進 content
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            thinking_chars=len(message.get("thinking") or ""),
            backoff_retries=retries,
        )


class ApiLLM:
    route = "api"
    # claude-sonnet-5-6 實測關不掉思考 (ROUTE-PROBE-20270101.md); 這裡只是盡力送出
    thinking_mode = json.dumps({"reasoning_effort": "none"})

    def __init__(self, model: str, timeout: int) -> None:
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get("AUTH_KEY")
        if not api_key:
            raise RuntimeError("AUTH_KEY is not set; put it in .env")
        self.model = bare_name(model)
        self.client = ChatOpenAI(
            model=self.model,
            base_url=API_BASE_URL,
            api_key=api_key,
            temperature=TEMPERATURE,
            reasoning_effort="none",
            # ChatOpenAI 會把 max_tokens 改名為 max_completion_tokens, 故走 extra_body
            extra_body={"max_tokens": MAX_OUTPUT_TOKENS},
            timeout=timeout,
            max_retries=0,  # 退避只由 with_backoff 控制
        )

    def invoke(self, prompt: str) -> Reply:
        # reasoning_content 不會被 ChatOpenAI 帶進 content, 等同剝除
        message, retries = with_backoff(lambda: self.client.invoke(prompt), self.model)
        usage = message.usage_metadata or {}
        return Reply(
            content=str(message.content),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            thinking_tokens=(usage.get("output_token_details") or {}).get("reasoning"),
            backoff_retries=retries,
        )


def make_llm(model: str, timeout: int) -> LabOllamaLLM | ApiLLM:
    route = route_of(model)
    if route == "lab11434":
        return LabOllamaLLM(model, timeout)
    if route == "api":
        return ApiLLM(model, timeout)
    raise ValueError(f"unrouted model: {model!r}")
