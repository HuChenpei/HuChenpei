"""agent_loop.py —— 从零手写的工具调用循环（不借助任何 Agent 框架）

跑法：
    cd D:\\learning\\starter
    .\\.venv\\Scripts\\python.exe agent_loop.py

整个文件只讲一件事：**模型从不执行任何函数。**
它只负责「申请」——输出一段 {name, arguments} 的 JSON；
真正动手的是下面 execute_tool 那一行。

一次完整的工具调用，messages 会这样长：

    ① user        问题
    ② assistant   tool_calls=[{id, function:{name, arguments}}]    ← 模型的申请（content 通常为空）
    ③ tool        tool_call_id=<②里的 id>, content=<执行结果>       ← 你的回执，一个申请配一条回执
    ④ assistant   最终答案（这条没有 tool_calls → 循环结束）

要点：
  · 模型一轮可以申请**多个**工具（②里有几个 tool_calls），那 ③ 就要有几条回执，id 一一对应。
  · ② 这条 assistant 消息必须原样存回 messages，否则 ③ 出现时服务端找不到"这单是哪来的" → 400。
  · arguments 是**字符串**（里面装着 JSON），必须先 json.loads 再校验，再执行。

SOP：申请 → 执行 → 回填 → 再问。这个文件就是把这句话写成了代码。
"""

import ast
import datetime
import json
import operator
import os

from common import chat, text_of

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_PATH = os.path.join(BASE_DIR, "data", "handbook.md")

# 回填给模型的工具结果最多留这么长。
# 原因：messages 每轮都要整份重发，一条 5KB 的搜索结果会被后面每一轮重复计费。
MAX_TOOL_CHARS = 1200

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。"
    "涉及当前时间、精确算术、或本地手册里的内容时，必须先调用工具，不要凭记忆回答。"
    "工具返回 error 时，换一个参数或换一个工具再试，不要原样重试。"
    "拿到足够信息后，直接给出最终答案。"
)


# ================================================================ 1. 工具实现
# 模型永远碰不到这几行。它只能"请求"，这里才真的跑。


def get_current_time() -> dict:
    """返回本机时间。故意不带参数——演示「零参数工具」怎么写。"""
    now = datetime.datetime.now()
    return {
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": now.strftime("%A"),
        "note": "本机时区（UTC+8）",
    }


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
    """只允许数字和四则运算。绝不要对模型给的字符串用 eval()。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("只支持数字、+ - * / % ** 和括号")


def calculate(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        return {"error": f"表达式语法错误：{e}"}
    return {"expression": expression, "result": _eval(tree.body)}


def search_handbook(query: str, top_k: int = 2) -> dict:
    """极简关键词检索：不联网、不向量化，够验证链路就行（W3 才做真的 RAG）。"""
    if not os.path.exists(HANDBOOK_PATH):
        return {"error": "data/handbook.md 不存在，检查路径"}

    with open(HANDBOOK_PATH, encoding="utf-8") as f:
        text = f.read()

    terms = [t for t in query.replace("，", " ").replace("？", " ").split() if len(t) >= 2]
    if not terms:
        return {"error": "query 至少给一个 2 字以上的关键词", "got": query}

    scored = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 8:
            continue
        hit = sum(min(line.lower().count(t.lower()), 3) for t in terms)
        if hit:
            scored.append((hit, line))
    scored.sort(key=lambda x: -x[0])

    limit = max(1, min(int(top_k), 5))
    hits = [{"score": s, "text": line[:240]} for s, line in scored[:limit]]
    if not hits:
        return {"query": query, "hits": [], "note": "没命中，换更短的关键词再试"}
    return {"query": query, "hits": hits}


# ================================================================ 2. 工具描述
# 这一段是给「模型」看的说明书，不是给你看的。
# description 写得好不好，直接决定它选不选、填得对不对——这是 prompt 工程的一部分。

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "查询**现在**的日期、时间与星期。"
                "当用户问今天几号、现在几点、今天星期几，或需要用当前时间做换算时调用。"
                "不要用它推测过去或未来的时间。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "对算术表达式求值，支持 + - * / % ** 和括号。"
                "当用户给出算式、或需要精确数值结果时调用。"
                "不要用它做单位换算、日期推算、统计或文本处理。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只含数字、运算符和括号的表达式，例如 (1234 * 5678) / 100",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_handbook",
            "description": (
                "在本地手册 data/handbook.md 里按关键词检索原文片段。"
                "当用户问手册里讲过什么、有什么规定、需要引用原文时调用。"
                "不用于联网查实时信息，也不用于计算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，1~4 个词，用空格分隔，不要写成整句问句",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回几条片段，默认 2",
                        "minimum": 1,
                        "maximum": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
]

REGISTRY = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_handbook": search_handbook,
}

# schema 里声明过的参数名。用来丢掉模型臆造出来的字段（官方文档明说它会这么干）。
ALLOWED_ARGS = {
    t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOLS
}


# ================================================================ 3. 执行器
def parse_arguments(raw: str):
    """arguments 是字符串，要解析成 dict；解析失败要把错误告诉模型，而不是自己吞掉。"""
    if not raw:
        return {}, None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"parameters 不是合法 JSON（{e}），请重新生成"
    if not isinstance(data, dict):
        return {}, f"parameters 必须是 JSON 对象，实际是 {type(data).__name__}"
    return data, None


def execute_tool(name: str, args: dict) -> dict:
    """调用工具。任何异常都变成结构化结果返回，绝不把异常抛出去。

    为什么？抛异常会打断整个循环，用户看到 500；
    而把错误回填给模型，它有机会换个参数重试、或换一个工具——
    「失败了也要让你知道为什么」是 Agent 能自愈的前提。
    """
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"没有名为 {name} 的工具", "available": sorted(REGISTRY)}

    unknown = {k: v for k, v in args.items() if k not in ALLOWED_ARGS[name]}
    clean = {k: v for k, v in args.items() if k in ALLOWED_ARGS[name]}

    try:
        result = fn(**clean)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "hint": "检查参数格式后重试，或换一个工具"}

    if unknown:
        result["ignored_args"] = unknown
    return result


# ================================================================ 4. 主循环
# 下面三个小函数只是为了让主循环那 7 行看得清楚，没有业务含义。


def as_assistant(msg) -> dict:
    """把模型的回复转成「可以存回 messages 的字典」——格式必须和请求时一致。"""
    return {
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


def as_tool(tool_call_id: str, result: dict) -> dict:
    """回执。tool_call_id 就是回执上的单号，填错 / 不填，模型对不上账。"""
    content = json.dumps(result, ensure_ascii=False)
    if len(content) > MAX_TOOL_CHARS:
        content = content[:MAX_TOOL_CHARS] + " ...(已截断)"
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def dump(step: int, messages: list) -> None:
    """把 messages 打成一张表：谁在第几条、带着哪个 tool_call_id、申请了哪些 call。

    比 print(json.dumps(messages)) 好读的地方：能一眼看出「申请」和「回执」对不对得上。
    """
    print(f"\n--- 第 {step} 轮 --- 共 {len(messages)} 条")
    for i, m in enumerate(messages):
        ids = ",".join(tc["id"][-6:] for tc in m.get("tool_calls", []))
        tcid = str(m.get("tool_call_id", ""))[-6:]
        preview = str(m.get("content") or "").replace("\n", " ")[:26]
        print(f"  [{i}] {m['role']:<9} tcid={tcid:<7} calls={ids:<14} {preview!r}")


def run_agent(question: str, max_steps: int = 6, verbose: bool = True) -> str:
    """这就是 W2 的全部内容：一个 while，加上四次消息往返。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        if verbose:
            dump(step, messages)

        msg = chat(messages, tools=TOOLS)          # ① 把「历史 + 工具清单」发给模型

        if not msg.tool_calls:                      # ② 没有申请 → 它说完了，收工
            return text_of(msg)

        messages.append(as_assistant(msg))          # ③ 申请先入账（少这一条 → 下一轮 400）

        for tc in msg.tool_calls:                   # ④ 一个申请配一条回执
            args, err = parse_arguments(tc.function.arguments)
            if verbose:
                print(f"[行动] {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
            result = {"error": err} if err else execute_tool(tc.function.name, args)
            if verbose:
                shown = json.dumps(result, ensure_ascii=False)
                print(f"[观察] {shown[:160]}")
            messages.append(as_tool(tc.id, result))

    return f"超过最大步数 {max_steps}，已中断"


# ================================================================ 5. 三个用例
if __name__ == "__main__":
    cases = [
        ("一次要两个工具（一轮里多个 tool_calls）", "现在几点？另外帮我算一下 1234 * 5678 等于多少。"),
        ("单工具 + 参数是关键词", "手册里关于软件工程培养方案讲了什么？"),
        ("不需要工具（观察 1 轮就结束）", "用一句话解释什么是函数。"),
    ]

    for title, question in cases:
        print("=" * 62)
        print(title)
        print("=" * 62)
        print(f"问：{question}")
        answer = run_agent(question)
        print(f"\n答：{answer}\n")

    print("=" * 62)
    print("过 W2 自检三问（不看代码答）：")
    print("  1. 为什么 assistant 那条 tool_calls 消息必须存回 messages？不存会怎样？")
    print("  2. 为什么 tool 消息一定要带 tool_call_id？填错会怎样？")
    print("  3. 一轮返回 2 个 tool_calls，要 append 几条消息？分别是什么角色？")
    print("=" * 62)
