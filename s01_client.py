"""s01 —— 阶段一：把「调一次模型」彻底搞明白。

对应计划表：W1（2026-11-02 ~ 11-08）

跑法：
    python s01_client.py

做完这四步你才算过了 W1：
    1. 普通调用：能看到一句话回复
    2. 流式调用：字是一个一个出来的
    3. 结构化输出：稳定拿到能被 Pydantic 校验的 JSON
    4. 成本意识：每次调用都知道花了多少 token、多少钱

核心认知（面试会问）：
    模型不记得任何东西。你每次传的 messages 就是它的全部记忆。
    「多轮对话」= 你每次把历史消息完整再传一遍。
"""

import json
import re

from pydantic import BaseModel, ValidationError

import common
from common import MODEL, chat, stream_chat, text_of


# ---------------------------------------------------------------- 1. 普通调用
def step1_basic():
    messages = [
        {"role": "system", "content": "你是技术面试官，回答不超过 80 字。"},
        {"role": "user", "content": "用一个例子解释什么是 function calling。"},
    ]
    reply = chat(messages)
    print("【1. 普通调用】")
    print(text_of(reply))
    print()


# ---------------------------------------------------------------- 2. 流式调用
def step2_stream():
    messages = [{"role": "user", "content": "用三句话说明 RAG 为什么需要重排序。"}]
    print("【2. 流式输出】（应该看到字逐步出现，而不是整段蹦出来）")
    for piece in stream_chat(messages):
        print(piece, end="", flush=True)
    print("\n")


# ---------------------------------------------------------------- 3. 结构化输出
class Resume(BaseModel):
    """我们希望模型稳定吐出这个结构。"""

    name: str
    years_of_experience: int
    skills: list[str]


SAMPLE = "我叫李雷，做了三年后端，主要写 Python 和 Go，接触过 Kafka 和 Redis。"

SYSTEM_PROMPT = (
    "你是信息抽取器。只输出 JSON，不要解释，不要 markdown 围栏。\n"
    "字段：name(string)、years_of_experience(int)、skills(string 数组)。"
)


def parse_json_loose(raw: str) -> dict:
    """剥掉 ```json 围栏和前后废话，只解析最外层那个对象。"""
    text = raw.strip()

    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    return json.loads(text)


def extract(text: str, max_retry: int = 2) -> Resume:
    """抽取 + 校验 + 失败回填重试，最多重试 max_retry 次。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]

    for attempt in range(max_retry + 1):
        raw = text_of(chat(messages, temperature=0))

        try:
            return Resume(**parse_json_loose(raw))
        except (json.JSONDecodeError, ValidationError) as e:
            detail = str(e).split("\n")[1] if "\n" in str(e) else str(e)
            print(f"    [第 {attempt + 1} 次] {type(e).__name__}：{detail}")

            if attempt == max_retry:
                break

            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一轮输出不符合要求：{detail}\n"
                        "请只输出修正后的 JSON，不要解释。"
                    ),
                }
            )

    raise RuntimeError(f"重试 {max_retry} 次仍未通过校验")


def step3_structured():
    print("【3. 结构化输出】")
    try:
        obj = extract(SAMPLE)
        print(obj.model_dump_json(indent=2))
    except RuntimeError as e:
        print(f"抽取失败：{e}")
    print()


# ---------------------------------------------------------------- 4. 成本
def step4_cost():
    print("【4. 成本】")
    chat([{"role": "user", "content": "用一句话解释 token 是什么。"}], temperature=0)

    usage = common.LAST_USAGE
    if not usage:
        print("    没拿到 usage")
        return

    cost_in = usage.prompt_tokens / 1000 * common.PRICE_IN
    cost_out = usage.completion_tokens / 1000 * common.PRICE_OUT
    print(
        f"    输入 {usage.prompt_tokens} tok（¥{cost_in:.4f}）· "
        f"输出 {usage.completion_tokens} tok（¥{cost_out:.4f}）· "
        f"本次 ¥{cost_in + cost_out:.4f}"
    )
    print()


if __name__ == "__main__":
    print(f"当前模型：{MODEL}\n")
    step1_basic()
    step2_stream()
    step3_structured()
    step4_cost()

    print("=" * 60)
    print("过 W1 的自检三问：")
    print("  1. messages 里 role 有哪几种？tool 消息是什么时候出现的？")
    print("  2. 流式的时候，最后一个 chunk 里 choices 是什么？为什么代码要判空？")
    print("  3. temperature=0 就一定每次输出一样吗？（提示：想想并发和浮点）")
