"""json_lab.py —— Day 4：让模型吐出「程序能直接用」的东西。

前三天你都在跟「文字」打交道：模型说一段话，你看一眼。
但从今天开始，你需要模型输出的是「数据」——能被代码解析、校验、入库的数据。

这是所有 Agent 的前提：工具调用的参数、RAG 的引用、Agent 的决策，
全都是结构化的东西。模型做不到，Agent 就不成立。

跑法（每个实验单独跑）：
    .venv\\Scripts\\python.exe json_lab.py 1
    ...
    .venv\\Scripts\\python.exe json_lab.py 5

五个实验，难度递进：
    1. 只靠 prompt 说「输出 JSON」—— 看它有多不靠谱
    2. JSON mode —— 保证是合法 JSON，但字段不一定对
    3. Pydantic 校验 + 失败重试 —— 核心工程模式
    4. function calling 强制 schema —— 最稳的一种
    5. max_tokens 截断 —— 一个会静默毁掉一切的坑
"""

import json
import os
import re
import sys
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    max_retries=0,
)
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

# 一段故意「不好抽」的简历文本
RESUME = (
    "李雷，做后端开发三年多了，主要用 Python 和 Go，"
    "也写点 SQL。人现在在杭州，接受远程。目前在看机会。"
)

# 目标结构：注意 city 是枚举，而原文是「杭州」—— 模型很可能直接照抄，
# 于是校验失败。这正是我们要演示的。
CITY = Literal["北京", "上海", "广州", "深圳"]


class Candidate(BaseModel):
    name: str
    years_of_experience: int
    skills: list[str]
    city: CITY | Literal[""] = ""
    city_raw: str = ""
    open_to_remote: bool


def call(messages, **kw):
    params = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    params.update(kw)
    return client.chat.completions.create(**params)


# =====================================================================
# 工具函数：宽松地解析 JSON
# =====================================================================
def parse_json_loose(text):
    """把模型输出里的 JSON 抠出来。

    为什么需要这个？因为模型极爱加 markdown 代码块围栏：
        ```json
        {"a": 1}
        ```
    这时候 json.loads 会直接报错。真实项目里这个函数是必需品。
    """
    text = text.strip()

    # 去掉 ```json ... ``` 围栏
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()

    # 去掉前后多余的话，只留最外层 {...}
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    return json.loads(text)


def count_ok(n=5):
    """跑 n 次，统计「能被 json.loads 解析」的比例。"""
    ok = 0
    for i in range(n):
        resp = call(
            [
                {
                    "role": "user",
                    "content": f"从这段文本抽取姓名、年限、技能，用 JSON 输出：{RESUME}",
                }
            ]
        )
        raw = resp.choices[0].message.content
        if i == 0:
            print(f"  第1次的原始输出：\n    {raw[:160]!r}\n")
        try:
            json.loads(raw)
            ok += 1
            print(f"  第{i + 1}次：直接解析成功")
        except json.JSONDecodeError:
            try:
                parse_json_loose(raw)
                print(f"  第{i + 1}次：⚠️ 裸解析失败，宽松解析成功（加了围栏或多余的话）")
            except Exception:  # noqa: BLE001
                print(f"  第{i + 1}次：❌ 完全无法解析")
    return ok


# =====================================================================
# 实验 1：只靠 prompt 约束
# =====================================================================
def exp1_prompt_only():
    print("=" * 62)
    print("实验 1：只靠 prompt 说「输出 JSON」")
    print("=" * 62)

    ok = count_ok(5)
    print(f"""
结果：5 次里，裸 json.loads 成功 {ok} 次

观察点：
  · 大多数情况它会输出 JSON，但经常裹一层 ```json ... ```
  · 它还会很热心地加一句「以下是抽取结果：」
  · 这两种都让 json.loads 直接报错
  · 靠 prompt 约束 = 靠自觉。能用，但不能依赖。
""")


# =====================================================================
# 实验 2：JSON mode
# =====================================================================
def exp2_json_mode():
    print("=" * 62)
    print("实验 2：打开 JSON mode（response_format）")
    print("=" * 62)

    print("\n【A：prompt 里没有出现「json」这个词】")
    try:
        call(
            [{"role": "user", "content": f"从这段文本抽取姓名、年限、技能：{RESUME}"}],
            response_format={"type": "json_object"},
        )
        print("  居然成功了（不同网关行为不同）")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ 直接报错：{type(e).__name__}")
        print(f"     {str(e)[:180]}")
        print("  → 这是 JSON mode 的硬性要求：prompt 里必须出现 json 这个词")

    print("\n【B：prompt 里明确写了「输出 JSON」】")
    ok = 0
    for i in range(5):
        resp = call(
            [{"role": "user", "content": f"抽取姓名、年限、技能，输出 JSON：{RESUME}"}],
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        try:
            json.loads(raw)
            ok += 1
            print(f"  第{i + 1}次：✓ 合法 JSON")
        except json.JSONDecodeError:
            print(f"  第{i + 1}次：❌ 仍然不合法（很少见）")

    print(f"""
结果：5 次里成功 {ok} 次

观察点：
  · JSON mode 的第一道门槛：prompt 里必须有 json 这个词，否则直接报错
    这是官方文档里写的，但很多人不看，第一次用就撞上
  · 它保证的是「语法合法」，不是「字段对」
  · 它可能给你 {{"姓名": "李雷"}} 这种中文 key，也可能少字段、多字段
  · 所以：JSON mode 解决了「能不能解析」，没解决「能不能用」
""")


# =====================================================================
# 实验 3：Pydantic 校验 + 失败重试（核心）
# =====================================================================
def extract_with_retry(text, model_cls, max_retry=2, verbose=True):
    """把「抽取 + 校验 + 失败回填重试」封装成一个函数。

    这是本篇最重要的 20 行。生产环境里几乎所有结构化抽取都是这个形状。
    """
    messages = [
        {
            "role": "system",
            "content": (
                "你是信息抽取器。只输出 JSON，不要任何解释。\n"
                f"字段：{list(model_cls.model_fields)}\n"
                f"其中 city 只能是：{' / '.join(CITY.__args__)}\n"
                "city_raw 填原文里的城市原名，照抄不要改；"
                "city 从枚举里选最接近的一个，没有匹配就填空字符串。"
            ),
        },
        {"role": "user", "content": text},
    ]

    for attempt in range(max_retry + 1):
        resp = call(messages, response_format={"type": "json_object"})
        raw = resp.choices[0].message.content

        if verbose:
            print(f"\n  --- 第 {attempt + 1} 次尝试 ---")
            print(f"  模型输出：{raw[:150]}")

        try:
            data = parse_json_loose(raw)
            obj = model_cls(**data)
            if verbose:
                print(f"  ✓ 校验通过：{obj.model_dump()}")
            return obj, attempt + 1

        except ValidationError as e:
            # 关键：把「哪错了一行」原样告诉模型，而不是只说「错了」
            #
            # 注意这里的取舍：Pydantic 的完整报错有 4 行，全发过去浪费 token；
            # 只发字段名（"city"）又太含糊，模型只能瞎猜。
            # 折中：字段名 + 原因，两行。
            lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
            err = " / ".join(lines[1:3]) if len(lines) >= 3 else lines[-1]
            if verbose:
                print("  ✗ 校验失败。Pydantic 给出的完整报告：")
                for line in str(e).splitlines():
                    print(f"      {line}")
                print("\n  → 现在把这条错误原样发回给模型：")
                print(f"      「上面的输出不符合要求，错误是：{err}」")
                print("      「请重新输出，只输出修正后的 JSON，不要解释。」")
                print("  → 模型读到这句，就知道自己哪里错了，下一轮会改")

            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上面的输出不符合要求，错误是：{err}\n"
                        "请重新输出，只输出修正后的 JSON，不要解释。"
                    ),
                }
            )
        except json.JSONDecodeError:
            if verbose:
                print("  ✗ 不是合法 JSON，重试")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "上一轮不是合法 JSON，请只输出 JSON。"})

    raise RuntimeError(f"重试 {max_retry} 次仍未通过校验")


def exp3_pydantic_retry():
    print("=" * 62)
    print("实验 3：Pydantic 校验 + 把错误回填给模型")
    print("=" * 62)
    print(f"\n目标结构：{Candidate.model_fields.keys()}")
    print(f"注意 city 是枚举：{'/'.join(CITY.__args__)}，而原文说「在杭州」\n")

    obj, tries = extract_with_retry(RESUME, Candidate)
    print(f"""
用了 {tries} 次尝试。

观察点：
  · 第一次几乎一定失败：原文是「杭州」，枚举里没有 → 校验报错
  · 把报错原文回填后，模型会自己改 —— 但注意它改成了什么

  ⚠️ 这个实验最值钱的地方（改造前后对比）：
     改造前：city 是必填枚举 → 模型被逼着选一个「上海」。
             它不是在推理，是被枚举逼着瞎选。真实的杭州丢了，
             换来一个「合法但错误」的值 —— 比报错更危险，因为下游会当真。

     改造后：city 允许留空 + city_raw 存原值 → 模型输出
             city=""、city_raw="杭州"。
             真实信息保住了，没有编造；枚举只做「能映射时映射」这一件事。

  · 这就是 schema 设计里的「留出口」：
       能映射就映射，不能映射就存原值，永远不要逼模型二选一。

  · 所以「校验通过」不等于「抽取正确」。校验只管格式，不管事实。
  · 这就是为什么 RAG 要做引用溯源 —— 让每个结论都能回到原文。
""")


# =====================================================================
# 实验 4：function calling 强制 schema
# =====================================================================
def exp4_tool_schema():
    print("=" * 62)
    print("实验 4：用 function calling 强制 schema（最稳）")
    print("=" * 62)

    tool = {
        "type": "function",
        "function": {
            "name": "save_candidate",
            "description": "保存抽取到的候选人信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "years_of_experience": {"type": "integer"},
                    "skills": {"type": "array", "items": {"type": "string"}},
                    "city": {"type": "string", "enum": list(CITY.__args__)},
                    "open_to_remote": {"type": "boolean"},
                },
                "required": ["name", "years_of_experience", "skills", "city", "open_to_remote"],
            },
        },
    }

    resp = call(
        [{"role": "user", "content": f"抽取候选人信息：{RESUME}"}],
        tools=[tool],
        tool_choice="auto",
    )

    msg = resp.choices[0].message
    if msg.tool_calls:
        args = json.loads(msg.tool_calls[0].function.arguments)
        print(f"\n  模型通过工具调用返回：{args}")
        obj = Candidate(**args)
        print(f"  ✓ 直接通过 Pydantic 校验：{obj.model_dump()}")
    else:
        print(f"\n  模型没有调工具，直接回答：{msg.content[:100]}")

    print(f"""
观察点：
  · schema 写在 tool 的 parameters 里，模型输出时会被「框」在字段和类型内
  · 这是目前最稳的方式：字段名、类型、枚举都在协议层约束住了
  · 而且它和 W2 要学的工具调用是同一套机制 —— 你现在就在用未来的知识
  · 代价：只能固定几个 schema，动态字段不如纯 JSON 灵活
""")


# =====================================================================
# 实验 5：max_tokens 截断
# =====================================================================
def exp5_truncation():
    print("=" * 62)
    print("实验 5：max_tokens 截断 —— 一个静默的坑")
    print("=" * 62)

    resp = call(
        [{"role": "user", "content": f"抽取这段文本的所有信息，输出 JSON：{RESUME}"}],
        response_format={"type": "json_object"},
        max_tokens=25,
    )
    raw = resp.choices[0].message.content
    print(f"\n  finish_reason = {resp.choices[0].finish_reason}")
    print(f"  输出：{raw!r}")

    try:
        parse_json_loose(raw)
        print("  ✓ 意外地能解析")
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ 解析失败：{type(e).__name__}")

    print(f"""
观察点：
  · finish_reason 会变成 "length"，说明被截断了
  · 这时候 JSON 是「半截」的，花括号都没闭合
  · 真实项目里必须检查 finish_reason，否则用户会看到解析报错
  · 更阴险的情况：截断正好落在合法位置，你不报错但数据是残缺的

  所以生产代码里应该这样写：
      if resp.choices[0].finish_reason == "length":
          raise TruncatedError("输出被截断，请调大 max_tokens")
""")


EXPS = {
    "1": exp1_prompt_only,
    "2": exp2_json_mode,
    "3": exp3_pydantic_retry,
    "4": exp4_tool_schema,
    "5": exp5_truncation,
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "3"
    if which in EXPS:
        EXPS[which]()
    else:
        print(f"可选：{', '.join(EXPS)}")
