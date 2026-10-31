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


def extract(text: str) -> Resume:
    """把一段自由文本抽成结构化对象。

    TODO(必须) 现在的写法有两个洞，你必须补上：
      1. 模型可能返回 ```json ... ``` 包着，正则要能剥掉
      2. 校验失败时没有重试——把错误信息回填给模型，让它自己改，
         最多重试 2 次。这是「结构化输出」在工程上的标准做法。
    """
    prompt = (
        "从下面的文本中抽取信息，只输出 JSON，不要任何解释和 markdown 标记。\n"
        '字段：name(string), years_of_experience(int), skills(string 数组)\n'
        f"文本：{text}"
    )
    raw = text_of(chat([{"role": "user", "content": prompt}], temperature=0))

    # TODO(必须) 改成更稳的 JSON 提取
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    data = json.loads(cleaned)
    return Resume(**data)


def step3_structured():
    print("【3. 结构化输出】")
    try:
        obj = extract(SAMPLE)
        print(obj.model_dump_json(indent=2))
    except (json.JSONDecodeError, ValidationError) as e:
        print(f"解析失败（这就是你要修的地方）：{type(e).__name__}: {e}")
    print()


# ---------------------------------------------------------------- 4. 成本
def step4_cost():
    """TODO(必须) 在 common.chat 里把 resp.usage 返回出来，
    或者在这里自己再调一次拿到 usage，算出这次调用花了多少钱。

    面试常问：「你这个系统一次任务多少钱？」答不上来就是没做过。
    """
    print("【4. 成本】现在 common.chat 只打印了 token，没有算钱。")
    print("    任务：把 usage 传出来，按单价算出金额，打印成「本次 ¥0.0042」。")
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
