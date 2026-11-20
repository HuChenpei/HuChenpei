import ast
import datetime
import json
import operator
import os
import time
import zoneinfo
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from common import chat, text_of

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_PATH = os.path.join(BASE_DIR, "data", "handbook.md")

TOOL_TIMEOUT = 10.0
MAX_WORKERS = 4
MAX_TOOL_CONTENT = 1200
MAX_STEPS = 8
REPEAT_LIMIT = 3

SIDE_EFFECT_TOOLS = {"remember"}

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。"
    "先判断需要哪些信息，再一次性把要调的工具都提出来，能同时做的不要分两轮。"
    "工具返回 ok=false 时，读 error.type 和 hint：参数错就改参数，超时就调小耗时参数或换工具，"
    "工具不存在就换 available 里的工具。同一个失败不要原样重试。"
    "拿到足够信息后直接给出最终答案，不要多余地反复调用。"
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
            return {"error": f"无法识别的时区：{timezone}", "supported": sorted(_FALLBACK_OFFSETS)}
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
        return {"error": f"表达式语法错误：{expression}", "hint": "只传纯算术表达式，例如 (3+4)**2"}
    return {"expression": expression, "result": _eval(tree.body)}


def search_handbook(query: str, top_k: int = 3) -> dict:
    if not os.path.exists(HANDBOOK_PATH):
        return {"error": "找不到 data/handbook.md"}

    with open(HANDBOOK_PATH, encoding="utf-8") as f:
        text = f.read()

    terms = [t for t in query.replace("，", " ").replace("？", " ").split() if len(t) > 1]
    if not terms:
        return {"error": "query 里至少给一个 2 字以上的关键词"}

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
    hits = [{"score": total, "snippet": line[:300]} for _, total, _, line in ranked[:limit]]
    if not hits:
        return {"error": f"手册里没有命中「{query}」", "hint": "换更短更常见的关键词，例如「实习」「学分」"}
    return {"query": query, "count": len(hits), "hits": hits}


MEMORY = {}


def remember(key: str, value: str) -> dict:
    MEMORY[key] = value
    return {"stored": key, "keys": sorted(MEMORY)}


def recall(key: str) -> dict:
    if key not in MEMORY:
        return {"error": f"没有记住「{key}」", "known_keys": sorted(MEMORY)}
    return {"key": key, "value": MEMORY[key]}


def slow_lookup(query: str, delay_seconds: int = 15) -> dict:
    delay = max(0, min(int(delay_seconds), 30))
    time.sleep(delay)
    return {
        "query": query,
        "delay_seconds": delay,
        "note": "这是刻意放慢的模拟接口，返回内容为占位数据",
        "results": [f"{query} 的占位结果"],
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "查询指定时区的当前日期、时间与星期。用户问到今天几号、现在几点、今天星期几时调用。模型自身不知道当下时间。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA 时区名，例如 Asia/Shanghai、America/New_York；未指定时填 Asia/Shanghai。",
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
            "description": "对纯算术表达式求值，支持 + - * / % 与 **(取幂) 和括号。用户给出算式或需要精确数值时调用。不用于单位换算、日期推算、统计分析。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只含数字、运算符与括号的算术表达式，例如 (1234 * 5678) / 100",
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
            "description": "在本地 data/handbook.md 里按关键词检索原文片段。用户问手册里怎么规定、有没有提到某内容时调用。不用于联网查最新事件，也不用于计算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，2 到 6 个词，空格分隔，不要写整句问句",
                    },
                    "top_k": {"type": "integer", "description": "返回条数，默认 3", "minimum": 1, "maximum": 8},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "把一条信息记进本轮会话的记忆表，供后续 recall 取回。用户要求记住某个结论、编号或中间结果时调用。会改变会话状态，不能与其他调用的结果互相并行依赖。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "记忆键，短英文或拼音，例如 total_score"},
                    "value": {"type": "string", "description": "要记住的内容，字符串形式"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": "从本轮会话的记忆表里按键取回之前 remember 过的内容。用户问「刚才那个结果是多少」这类需要复用已存信息的问题时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "要取回的键名，与 remember 时一致"}
                },
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "slow_lookup",
            "description": "一个刻意放慢的模拟外部接口，用于演示超时。只有用户明确要求测试超时或慢接口时才调用；查资料请用 search_handbook。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询的内容"},
                    "delay_seconds": {
                        "type": "integer",
                        "description": "模拟耗时秒数，默认 15，允许 0 到 30",
                        "minimum": 0,
                        "maximum": 30,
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
    "remember": remember,
    "recall": recall,
    "slow_lookup": slow_lookup,
}

PARAM_SPEC = {
    tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in TOOLS
}
REQUIRED = {
    tool["function"]["name"]: tool["function"]["parameters"].get("required", []) for tool in TOOLS
}


def ok(name, data):
    return {"ok": True, "tool": name, "data": data}


def fail(name, kind, message, hint=""):
    return {"ok": False, "tool": name, "error": {"type": kind, "message": message, "hint": hint}}


def schema_hint(name):
    parts = []
    for key, spec in PARAM_SPEC.get(name, {}).items():
        mark = "必填" if key in REQUIRED.get(name, []) else "可选"
        parts.append(f"{key}:{spec.get('type', 'any')}({mark})")
    return "{" + ", ".join(parts) + "}"


def parse_arguments(raw):
    if not raw:
        return {}, None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"parameters 不是合法 JSON：{e}"
    if not isinstance(data, dict):
        return {}, f"parameters 必须是 JSON 对象，实际是 {type(data).__name__}"
    return data, None


def _type_ok(expect, value):
    if expect == "string":
        return isinstance(value, str)
    if expect == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expect == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expect == "boolean":
        return isinstance(value, bool)
    if expect == "array":
        return isinstance(value, list)
    if expect == "object":
        return isinstance(value, dict)
    return True


def validate_arguments(name, args):
    spec = PARAM_SPEC.get(name, {})
    cleaned = {}
    dropped = []

    for key, value in args.items():
        if key not in spec:
            dropped.append(key)
            continue
        expect = spec[key].get("type")
        if expect == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        if not _type_ok(expect, value):
            return None, f"参数 {key} 应为 {expect}，实际是 {type(value).__name__}", dropped
        cleaned[key] = value

    missing = [key for key in REQUIRED.get(name, []) if key not in cleaned]
    if missing:
        return None, f"缺少必填参数：{missing}", dropped

    return cleaned, None, dropped


def execute_tool(name, args):
    fn = REGISTRY.get(name)
    if fn is None:
        return fail(
            name,
            "unknown_tool",
            f"没有名为「{name}」的工具",
            "可用的工具：" + ", ".join(sorted(REGISTRY)),
        )

    cleaned, arg_error, dropped = validate_arguments(name, args)
    if arg_error:
        return fail(name, "invalid_arguments", arg_error, "该工具的参数结构：" + schema_hint(name))

    try:
        data = fn(**cleaned)
    except Exception as e:
        return fail(
            name,
            "tool_exception",
            f"{type(e).__name__}: {e}",
            "检查参数后改一种写法，或换一个工具；不要原样重试",
        )

    if isinstance(data, dict) and data.get("error"):
        return fail(name, "tool_error", data["error"], data.get("hint", "换参数或换工具再试"))

    if dropped:
        data = {"data": data, "ignored_arguments": dropped} if isinstance(data, dict) else {"data": data}
    return ok(name, data)


class ToolCall:
    def __init__(self, id_, name, raw_arguments):
        self.id = id_
        self.name = name
        self.raw = raw_arguments
        self.args, self.arg_error = parse_arguments(raw_arguments)

    @property
    def signature(self):
        if self.arg_error:
            return f"{self.name}|BAD_JSON|{self.raw}"
        return self.name + "|" + json.dumps(self.args, sort_keys=True, ensure_ascii=False)


def execute_call(call):
    if call.arg_error:
        return fail(call.name, "invalid_arguments", call.arg_error, "该工具的参数结构：" + schema_hint(call.name))
    return execute_tool(call.name, call.args)


def clip(text, limit=MAX_TOOL_CONTENT):
    return text if len(text) <= limit else text[:limit] + " ...(已截断)"


def run_batch(calls, timeout=TOOL_TIMEOUT, verbose=True):
    if not calls:
        return []

    pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    results = []
    pending = []
    started = time.time()

    def collect(job):
        call, future, t0 = job
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            return fail(
                call.name,
                "timeout",
                f"工具 {call.name} 超过 {timeout:.0f}s 未返回",
                "调小耗时参数（例如 delay_seconds 降到 5 以下）或换一个工具；原样重试仍会超时",
            )
        except Exception as e:
            return fail(call.name, "tool_exception", f"{type(e).__name__}: {e}", "换参数或换工具再试")

    def flush():
        if not pending:
            return
        for job in pending:
            results.append(collect(job))
            if verbose:
                print(f"[观察] {clip(json.dumps(results[-1], ensure_ascii=False), 200)}")
        pending.clear()

    for call in calls:
        job = (call, pool.submit(execute_call, call), time.time())
        if call.name in SIDE_EFFECT_TOOLS:
            flush()
            if verbose:
                print(f"[行动] {call.name}({json.dumps(call.args, ensure_ascii=False)}) 串行 · 有副作用")
            results.append(collect(job))
            if verbose:
                print(f"[观察] {clip(json.dumps(results[-1], ensure_ascii=False), 200)}")
        else:
            pending.append(job)

    if pending and verbose:
        names = ", ".join(job[0].name for job in pending)
        print(f"[行动] 并行 {len(pending)} 个只读工具：{names}")
    flush()

    pool.shutdown(wait=False)

    if verbose and len(calls) > 1:
        print(f"[统计] 本次 {len(calls)} 个调用并行收尾，总耗时 {time.time() - started:.2f}s")
    return results


def run_agent(question, max_steps=MAX_STEPS, repeat_limit=REPEAT_LIMIT, timeout=TOOL_TIMEOUT, verbose=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    last_signature = None
    repeat_count = 0
    failure_counts = {}
    stats = {"steps": 0, "calls": 0, "errors": 0, "timeouts": 0}
    started = time.time()

    for step in range(1, max_steps + 1):
        stats["steps"] = step
        if verbose:
            print(f"\n--- 第 {step} 轮 ---")

        msg = chat(messages, tools=TOOLS)

        if not msg.tool_calls:
            answer = text_of(msg)
            if verbose:
                print(f"[最终] {answer}")
                print(
                    f"[统计] 轮次 {stats['steps']} · 工具调用 {stats['calls']} · "
                    f"失败 {stats['errors']} · 超时 {stats['timeouts']} · 总耗时 {time.time() - started:.2f}s"
                )
            return answer

        if verbose:
            print(f"[思考] {msg.content or '（空）—— 直接给出调用请求'}")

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

        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments) for tc in msg.tool_calls]

        signature = " || ".join(call.signature for call in calls)
        if signature == last_signature:
            repeat_count += 1
        else:
            last_signature = signature
            repeat_count = 1

        if verbose:
            print(f"[轮次] 第 {repeat_count} 次相同调用组合")

        if repeat_count >= repeat_limit:
            if verbose:
                print("[中断] 连续相同调用达到上限，模型卡在死循环")
            return f"已中断：连续 {repeat_count} 次提出完全相同的调用组合"

        results = run_batch(calls, timeout=timeout, verbose=verbose)
        stats["calls"] += len(calls)

        for call, result in zip(calls, results):
            if not result["ok"]:
                stats["errors"] += 1
                if result["error"]["type"] == "timeout":
                    stats["timeouts"] += 1

                key = call.signature
                failure_counts[key] = failure_counts.get(key, 0) + 1
                if failure_counts[key] > 1:
                    result["error"]["hint"] += f"（同一参数已第 {failure_counts[key]} 次失败，必须改参数或换工具）"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": clip(json.dumps(result, ensure_ascii=False)),
                }
            )

    return f"超过最大步数 {max_steps}，已中断"


if __name__ == "__main__":
    print("=" * 62)
    print("用例 1：一轮并行三个只读工具")
    print("=" * 62)
    run_agent("现在几点？再加一下手册里实习要多少学分，顺便算 1234 * 5678。")

    print("\n" + "=" * 62)
    print("用例 2：有副作用的工具必须串行")
    print("=" * 62)
    run_agent("先把我算的 7006652 记成 total，然后再取出来告诉我。")

    print("\n" + "=" * 62)
    print("用例 3：超时回填后让模型自己改")
    print("=" * 62)
    run_agent("用 slow_lookup 查一下 RAG 的重排序，慢一点没关系。")

    print("\n" + "=" * 62)
    print("用例 4：参数不存在时靠 error 自纠")
    print("=" * 62)
    run_agent("查一下手册里专业实习的要求。")
