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

# ---------------------------------------------------------------------------
# 关于「思考模式」（DeepSeek V4 默认是开启的，这里我们默认关掉）
#
# 开启时，模型会先输出一段推理（reasoning_content）再给最终答案：
#   好处：多步推理、数学、复杂决策更准
#   代价：更慢、更贵，而且有两个坑——
#     1. 思考模式下 temperature 参数会被忽略（不报错，但不起作用）
#     2. 请求里带 tools 时，必须把上一轮的 reasoning_content 原样传回，
#        否则接口直接返回 400
#
# 所以第一阶段先用非思考模式，把链路跑通、把参数搞明白。
# 想试思考模式（建议 W5 学 ReAct 的时候）：
#   chat(..., extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": "high"})
#   并在保存 assistant 消息时，额外存一个 "reasoning_content": msg.reasoning_content
# ---------------------------------------------------------------------------


def chat(messages, tools=None, temperature=0.2, **kwargs):
    """调一次模型，返回 assistant 的 message 对象。

    返回的是 message，不是字符串——因为要用到 message.tool_calls。
    """
    params = {"model": MODEL, "messages": messages, "temperature": temperature}
    if tools:
        params["tools"] = tools
        params["tool_choice"] = "auto"
    params.setdefault("extra_body", {})
    params["extra_body"].setdefault("thinking", {"type": "disabled"})
    params.update(kwargs)

    t0 = time.time()
    resp = client.chat.completions.create(**params)
    cost_s = time.time() - t0

    # 把最近一次的 usage 存成全局变量，方便上层统计累计成本
    global LAST_USAGE
    LAST_USAGE = resp.usage

    if resp.usage:
        print(
            f"    [用量] 输入 {resp.usage.prompt_tokens} tok · "
            f"输出 {resp.usage.completion_tokens} tok · 耗时 {cost_s:.2f}s"
        )
    return resp.choices[0].message


def stream_chat(messages, temperature=0.2):
    """流式：一段一段 yield 出来，前端就是一格一格出字。"""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        stream=True,
        extra_body={"thinking": {"type": "disabled"}},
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


# DeepSeek 官方定价（2026-10，高峰时段，单位：元 / 千 token）
#   deepseek-flash：输入 $0.3/百万，输出 $1.2/百万
#   按 1 美元 ≈ 7.1 元换算
#   低谷时段（北京时间 09:00-12:00、14:00-18:00 之外）价格减半
PRICE_IN = 0.0021
PRICE_OUT = 0.0085

# 最近一次调用的 usage。必须在模块级先声明：
# chat() 里虽然写了 global LAST_USAGE，但那只在"调用之后"才创建这个变量；
# 如果上层在第一次调用前就 `from common import LAST_USAGE`，会 ImportError。
LAST_USAGE = None


def cost_of(usage):
    """把 usage 换算成人民币。注意价格是按「千 token」定的，所以要除以 1000。"""
    if not usage:
        return 0.0
    return (
        usage.prompt_tokens / 1000 * PRICE_IN
        + usage.completion_tokens / 1000 * PRICE_OUT
    )
