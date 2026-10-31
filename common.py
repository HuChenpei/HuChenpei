"""common.py —— 所有练习共用的最小工具。

故意写得很简单：没有重试、没有超时、没有日志。
这些是你 s01 的第一个 TODO，自己加。

等你把 common.py 改硬之后，后面所有练习都会跟着变稳。
"""

import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL") or None
MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

if not API_KEY:
    sys.exit(
        "没读到 LLM_API_KEY。检查三件事：\n"
        "  1) starter/.env 存在吗（不是 .env.example）\n"
        "  2) 你在 starter/ 目录下运行脚本吗\n"
        "  3) .env 里写的是 LLM_API_KEY=sk-xxx 这种格式吗"
    )

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def chat(messages, tools=None, temperature=0.2, **kwargs):
    """调一次模型，返回 assistant 的 message 对象。

    返回的是 message，不是字符串——因为要用到 message.tool_calls。
    """
    params = {"model": MODEL, "messages": messages, "temperature": temperature}
    if tools:
        params["tools"] = tools
        params["tool_choice"] = "auto"
    params.update(kwargs)

    t0 = time.time()
    resp = client.chat.completions.create(**params)
    cost_s = time.time() - t0

    if resp.usage:
        print(
            f"    [用量] 输入 {resp.usage.prompt_tokens} tok · "
            f"输出 {resp.usage.completion_tokens} tok · 耗时 {cost_s:.2f}s"
        )
    return resp.choices[0].message


def stream_chat(messages, temperature=0.2):
    """流式：一段一段 yield 出来，前端就是一格一格出字。"""
    stream = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=temperature, stream=True
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


def text_of(message):
    """把 message 里的正文取出来，取不到返回空串。"""
    return message.content or ""


# 各家价格不一样，这里只是方便你算量级：元 / 千 token，自己按官网改
PRICE_IN = 0.001
PRICE_OUT = 0.002


def cost_of(usage):
    if not usage:
        return 0.0
    return usage.prompt_tokens * PRICE_IN + usage.completion_tokens * PRICE_OUT
