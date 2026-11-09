import ast
import datetime
import json
import operator
import os
import zoneinfo

from common import chat, text_of

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_PATH = os.path.join(BASE_DIR, "data", "handbook.md")
MAX_TOOL_CONTENT = 1200

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。"
    "涉及当前时间、精确算术、或本地手册里的内容时，必须先调用工具，不要凭记忆回答。"
    "工具返回 error 时，换一个参数或换一个工具再试，不要原样重试。"
    "拿到足够信息后，直接给出最终答案。"
)


_FALLBACK_OFFSETS = {
    "UTC": 0,
    "Asia/Shanghai": 8,
    "Asia/Tokyo": 9,
    "Asia/Seoul": 9,
    "Asia/Singapore": 8,
    "Asia/Dubai": 4,
    "Europe/London": 0,
    "Europe/Paris": 1,
    "Europe/Moscow": 3,
    "America/New_York": -5,
    "America/Chicago": -6,
    "America/Los_Angeles": -8,
    "America/Sao_Paulo": -3,
    "Australia/Sydney": 10,
}


def get_current_time(timezone: str = "Asia/Shanghai") -> dict:
    fallback = False
    try:
        tz = zoneinfo.ZoneInfo(timezone)
    except Exception:
        hours = _FALLBACK_OFFSETS.get(timezone)
        if hours is None:
            return {
                "error": f"无法识别的时区：{timezone}",
                "supported": sorted(_FALLBACK_OFFSETS),
            }
        tz = datetime.timezone(datetime.timedelta(hours=hours))
        fallback = True

    now = datetime.datetime.now(tz)
    result = {
        "timezone": timezone,
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": now.strftime("%A"),
        "utc_offset": now.strftime("%z"),
    }
    if fallback:
        result["note"] = "本机缺 tzdata，按固定偏移计算，夏令时可能不准"
    return result


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: lambda v: v,
}


def _eval(node):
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
    except SyntaxError:
        return {"error": f"表达式语法错误：{expression}"}
    return {"expression": expression, "result": _eval(tree.body)}


def search_handbook(query: str, top_k: int = 3) -> dict:
    if not os.path.exists(HANDBOOK_PATH):
        return {"error": "找不到 data/handbook.md，确认文件存在后再试"}

    with open(HANDBOOK_PATH, encoding="utf-8") as f:
        text = f.read()

    terms = [t for t in query.replace("，", " ").replace("？", " ").split() if len(t) > 1]
    if not terms:
        return {"error": "query 里的关键词太短，至少给两个 2 字以上的词"}

    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 8]

    ranked = []
    for line in lines:
        lowered = line.lower()
        counts = [lowered.count(t.lower()) for t in terms]
        total = sum(min(c, 5) for c in counts)
        if total == 0:
            continue
        ranked.append((all(c > 0 for c in counts), total, -len(line), line))

    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2]))

    limit = max(1, min(int(top_k), 8))
    hits = [
        {"score": total, "all_terms": all_hit, "snippet": line[:300]}
        for all_hit, total, _, line in ranked[:limit]
    ]
    if not hits:
        return {"query": query, "hits": [], "note": "手册里没有命中，换更短的关键词再试"}
    return {"query": query, "count": len(hits), "hits": hits}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "查询指定时区的当前日期、时间与星期。用户问到今天几号、现在几点、今天星期几，"
                "或需要以当前时间为基准做换算时调用。模型自身不知道当下时间。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA 时区名，例如 Asia/Shanghai、America/New_York；用户未指定时填 Asia/Shanghai。",
                    }
                },
                "required": ["timezone"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "对纯算术表达式求值，支持 + - * / % 与 **(取幂) 和括号。"
                "用户给出算式或需要精确数值结果时调用。不要用它做单位换算、日期推算或统计分析。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只含数字、运算符和括号的算术表达式，例如 (1234 * 5678) / 100",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_handbook",
            "description": (
                "在本地 data/handbook.md 里按关键词检索原文片段。"
                "用户问手册里有没有讲某个概念、手册怎么规定的，或需要引用手册原文时调用。"
                "不用于联网查最新事件，也不用于计算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，2 到 6 个词，用空格分隔，不要写成整句问句。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回片段条数，默认 3。",
                        "minimum": 1,
                        "maximum": 8,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

REGISTRY = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_handbook": search_handbook,
}

ARG_SPEC = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["properties"])
    for tool in TOOLS
}


def parse_arguments(raw):
    if not raw:
        return {}, None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"parameters 不是合法 JSON（{e}），请重新生成"
    if not isinstance(data, dict):
        return {}, f"parameters 必须是 JSON 对象，实际是 {type(data).__name__}"
    return data, None


def keep_known_args(name, args):
    allowed = ARG_SPEC.get(name, set())
    return {k: v for k, v in args.items() if k in allowed}


def execute_tool(name, args):
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"没有名为 {name} 的工具", "available": sorted(REGISTRY)}
    try:
        return fn(**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "hint": "检查参数格式后重试，或换一个工具"}


def clip(text, limit=MAX_TOOL_CONTENT):
    if len(text) <= limit:
        return text
    return text[:limit] + " ...(已截断)"


def run_agent(question, max_steps=6, repeat_limit=3, verbose=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    last_signature = None
    repeat_count = 0

    for step in range(1, max_steps + 1):
        if verbose:
            print(f"\n--- 第 {step} 轮 ---")

        msg = chat(messages, tools=TOOLS)

        if not msg.tool_calls:
            answer = text_of(msg)
            if verbose:
                print(f"[最终] {answer}")
            return answer

        if verbose:
            print(f"[思考] {msg.content or '（空）—— 不写想法，直接决定调工具'}")

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            name = tc.function.name
            args, arg_error = parse_arguments(tc.function.arguments)
            signature = name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False)

            if signature == last_signature:
                repeat_count += 1
            else:
                last_signature = signature
                repeat_count = 1

            if verbose:
                shown = json.dumps(keep_known_args(name, args), ensure_ascii=False)
                print(f"[行动] {name}({shown})  第 {repeat_count} 次相同动作")

            if arg_error:
                result = {"error": arg_error}
            elif repeat_count >= repeat_limit:
                result = {
                    "error": f"同一动作已连续 {repeat_count} 次，判定为死循环，停止执行",
                    "signature": signature,
                }
            else:
                result = execute_tool(name, keep_known_args(name, args))

            if verbose:
                print(f"[观察] {clip(json.dumps(result, ensure_ascii=False), 200)}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": clip(json.dumps(result, ensure_ascii=False)),
                }
            )

            if repeat_count >= repeat_limit:
                if verbose:
                    print("[中断] 触发重复动作保护，本轮结束")
                return f"已中断：模型连续 {repeat_count} 次要求同一个动作"

    return f"超过最大步数 {max_steps}，已中断"


if __name__ == "__main__":
    print("=" * 62)
    print("用例 1：一次要两个工具")
    print("=" * 62)
    run_agent("现在几点？另外帮我算一下 1234 * 5678 等于多少。")

    print("\n" + "=" * 62)
    print("用例 2：查本地手册")
    print("=" * 62)
    run_agent("手册里对专业实习有哪些要求？")

    print("\n" + "=" * 62)
    print("用例 3：单工具精确计算")
    print("=" * 62)
    run_agent("(3 + 4) ** 2 等于多少？")
