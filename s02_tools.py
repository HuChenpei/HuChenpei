"""s02 —— 阶段二：不用任何框架，手写 function calling 循环。

对应计划表：W2（2026-11-09 ~ 11-15）

跑法：
    python s02_tools.py

这一课是整个 Agent 的地基。你以后用的 LangGraph、Coze、Dify，
底层跑的都是你现在要手写的这个 while 循环。

核心认知（面试必问）：
    模型从来没有「执行」过任何函数。
    它只是输出了一个 JSON：{"name": "calculate", "arguments": "{\\"expression\\": \\"2+3\\"}"}
    真正执行的是你下面 execute_tool 这一行。
    所谓 Agent，就是「你写循环 + 模型决定下一步调什么」。

消息的四次往返：
    ① user         → 问问题
    ② assistant    → 我不直接答，我要调 calculate，参数是 ...
    ③ tool         → 这是 calculate 的结果（必须带 tool_call_id 对上号）
    ④ assistant    → 基于结果，最终答案是 ...
"""

import ast
import datetime
import json
import operator

from common import chat, text_of

# ================================================================ 工具实现
# 注意：这些是「真的会被执行的代码」。模型的输出只是「请求」，不是执行。


def get_current_time(timezone: str = "Asia/Shanghai") -> dict:
    """返回当前时间。故意做成假的简单版，够用就行。"""
    now = datetime.datetime.now()
    return {"timezone": timezone, "time": now.strftime("%Y-%m-%d %H:%M:%S"), "weekday": now.strftime("%A")}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    """只允许数字和四则运算。绝不要直接 eval 模型给的字符串。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("只支持数字和 + - * / % **")


def calculate(expression: str) -> dict:
    return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}


def search_web(query: str) -> dict:
    """离线桩：不联网，返回假数据。

    目的：先让「调用 → 回填 → 再生成」这条链路跑通。
    TODO(加餐) 接一个真实搜索 API（Tavily / Bocha / Serper 都有免费额度）。
    """
    fake = {
        "query": query,
        "results": [
            {"title": f"关于「{query}」的入门介绍", "snippet": "这是一条假数据，用来验证工具链路是否打通。"},
            {"title": f"「{query}」常见误区", "snippet": "同上，接入真实 API 后替换这里。"},
        ],
        "note": "STUB: 未接真实搜索，返回的是占位内容",
    }
    return fake


# ================================================================ 工具描述
# 这是给「模型」看的说明书，不是给「你」看的。
# description 写得越清楚，模型选错工具的概率越低——这是 prompt 工程的一部分。

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间。当用户问今天几号、现在几点、今天星期几时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "时区，默认 Asia/Shanghai"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除、取余、乘方。当需要精确数值计算时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的表达式，例如 '1234 * 5678' 或 '(3 + 4) ** 2'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "搜索互联网获取信息。当需要最新事实、外部资料、你不确定的知识时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"],
            },
        },
    },
]

REGISTRY = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_web": search_web,
}


# ================================================================ 执行器
def execute_tool(name: str, args: dict) -> dict:
    """调用工具，任何异常都变成结构化结果返回，而不是抛出去。

    为什么？因为抛异常会中断整个循环，用户看到 500；
    而把错误回填给模型，模型有可能自己换个参数重试，或者换一个工具。
    """
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"没有名为 {name} 的工具", "available": list(REGISTRY)}
    try:
        return fn(**args)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "hint": "检查参数格式后重试，或换一个工具"}


# ================================================================ 主循环
def run_agent(question: str, max_steps: int = 6) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是一个会使用工具的助手。需要外部信息或计算时必须调用工具，不要凭空回答。",
        },
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n--- 第 {step} 轮 ---")
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        msg = chat(messages, tools=TOOLS)

        # 情况 A：模型给出最终答案，循环结束
        if not msg.tool_calls:
            answer = text_of(msg)
            print(f"[思考] {answer}")
            return answer

        # 情况 B：模型要调工具。先把这条 assistant 消息存回历史（必须！）
        print(f"[思考] {msg.content or '（模型没写想法，直接要调工具）'}")
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # 依次执行，把结果作为 tool 消息回填
        #
        # TODO(必须) 现在是一个 for 循环串行执行。改成：
        #   1. 用 concurrent.futures 并发执行所有 tool_calls（注意：有副作用的工具不能并发）
        #   2. 全部执行完，再统一 append，保证 tool 消息的 id 都能对上
        #
        # TODO(必须) 加重复动作检测：把 (name, arguments) 做哈希，
        #   连续 3 次相同就中断循环并返回当前结果，防止模型死循环烧钱。
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                print(f"[警告] 参数不是合法 JSON：{tc.function.arguments!r}")

            print(f"[行动] {name}({json.dumps(args, ensure_ascii=False)})")
            result = execute_tool(name, args)
            print(f"[观察] {json.dumps(result, ensure_ascii=False)[:200]}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,   # 这个 id 必须和上面的 assistant 对上
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return f"超过最大步数 {max_steps}，已中断（这就是没有兜底的下场）"


if __name__ == "__main__":
    print("=" * 62)
    print("测试 1：需要两个工具协作")
    print("=" * 62)
    run_agent("现在几点？另外帮我算一下 1234 * 5678 等于多少。")

    print("\n" + "=" * 62)
    print("测试 2：模型可能直接答，也可能调用搜索")
    print("=" * 62)
    run_agent("帮我查一下 LangGraph 是什么。")

    print("\n" + "=" * 62)
    print("过 W2 的自检三问：")
    print("  1. 为什么 assistant 的 tool_calls 消息必须存回 messages？不存会怎样？")
    print("  2. 为什么 tool 消息一定要带 tool_call_id？")
    print("  3. 把 execute_tool 里的 try/except 去掉，再跑一次，观察会发生什么。")
    print("=" * 62)



#over