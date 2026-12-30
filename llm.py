"""
llm.py —— 课程配套的极简封装（原课代码里 from llm import LLM 用的就是这个文件）

用法：
    from openai import OpenAI
    from llm import LLM

    client = OpenAI(api_key=..., base_url=...)
    resp = LLM(client=client, messages=[{"role": "user", "content": "Hi"}],
               system="你说话的样子就像领英上的网红博主")
    print(resp.output_text)

说明：
- 优先走 Responses API（client.responses.create），一次调用拿到 output_text；
- 如果服务端不支持 /responses（部分兼容模式只支持 /chat/completions），自动降级；
- 两种路径都统一暴露 .output_text，写法不用改。
"""

from dataclasses import dataclass, field
from typing import Any


DEFAULT_MODEL = "qwen3.8-max"


@dataclass
class LLM:
    client: Any
    messages: list[dict]
    system: str | None = None
    model: str = DEFAULT_MODEL
    temperature: float | None = None
    # 结果字段，调用后自动填充
    output_text: str = field(default="", init=False)
    raw: Any = field(default=None, init=False)

    def __post_init__(self):
        kwargs: dict[str, Any] = {"model": self.model, "input": self.messages}
        if self.system:
            kwargs["instructions"] = self.system
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        try:
            # 1) 首选 Responses API
            self.raw = self.client.responses.create(**kwargs)
            self.output_text = getattr(self.raw, "output_text", "") or ""
        except Exception:
            # 2) 降级到 Chat Completions
            chat_messages = []
            if self.system:
                chat_messages.append({"role": "system", "content": self.system})
            chat_messages.extend(self.messages)

            chat_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": chat_messages,
            }
            if self.temperature is not None:
                chat_kwargs["temperature"] = self.temperature

            self.raw = self.client.chat.completions.create(**chat_kwargs)
            self.output_text = self.raw.choices[0].message.content or ""
