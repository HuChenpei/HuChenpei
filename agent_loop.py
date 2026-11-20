"""agent_loop.py —— 从零手写的工具调用循环（不借助任何 Agent 框架）

Day 9 做了：申请 → 执行 → 回填 → 再问。
Day 10 补上三件事，让它从「能跑」变成「不会一碰就崩」：

    ① 多工具选择   —— 5 个工具怎么不让模型选错？（答案在 description，不在代码）
    ② 并行执行     —— 一轮返回 3 个 tool_calls，串行 3.6s → 并发 1.2s
    ③ 失败/超时回填 —— 工具挂了、超时了，不抛异常，而是把「为什么」告诉模型，让它自己纠

跑法：
    cd D:\\learning\\starter
    .\\.venv\\Scripts\\python.exe agent_loop.py

三条必须记住的：

    · 模型从不执行任何函数。它只输出一个 {name, arguments} 的 JSON（申请）。
    · 每个申请必须配一条 role="tool" 的回执，用 tool_call_id 对号，缺一条就 400。
    · 工具失败不是「异常」，是「一种结果」——要回填给模型，不是抛给用户。
"""

import ast
import datetime
import json
import operator
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait

from common import chat, text_of

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_PATH = os.path.join(BASE_DIR, "data", "handbook.md")

MAX_TOOL_CHARS = 1200   # 回填内容上限：messages 每轮重发，长结果会被重复计费
TOOL_TIMEOUT = 8.0      # 一整批工具最多等这么久，超了就放弃（不是每个 8 秒）
MAX_PARALLEL = 4        # 线程池上限

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。"
    "涉及当前时间、精确算术、天气、本地手册或网页内容时，必须先调用工具，不要凭记忆回答。"
    "工具返回 error 时，读 hint 后换参数或换工具再试；确实拿不到就直接说明，不要编。"
    "拿到足够信息后，直接给出最终答案。"
)


# ================================================================ 1. 工具实现
# 模型永远碰不到这几行。它只能「请求」，这里才真的跑。


def get_current_time() -> dict:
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


_WEATHER = {
    "北京": "晴，18℃",
    "上海": "小雨，21℃",
    "广州": "多云，26℃",
    "深圳": "阴，27℃",
}


def get_weather(city: str) -> dict:
    """模拟网络请求：故意睡 1.2 秒，用来观察并行到底省了多少时间。"""
    time.sleep(1.2)
    if city not in _WEATHER:
        return {"error": f"没有「{city}」的天气数据", "supported": sorted(_WEATHER)}
    return {"city": city, "weather": _WEATHER[city], "note": "模拟数据"}


def fetch_url(url: str) -> dict:
    """模拟一个卡死的网页。睡 9 秒 > TOOL_TIMEOUT(8s)，用来触发批量超时。"""
    time.sleep(9)
    return {"url": url, "text": "（这里本该是网页正文）"}


# ================================================================ 2. 工具描述
# 这一段是给「模型」看的说明书，不是给你看的。
# 多工具选错的根因几乎都在这里：description 区分度不够，模型只能瞎猜。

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
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "查询某个中国城市的当前天气。"
                "仅当用户明确问天气时调用。不用于查询时间、计算或检索手册。"
                "只支持北京、上海、广州、深圳。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名，例如 北京、上海",
                        "enum": ["北京", "上海", "广州", "深圳"],
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "抓取一个网页的正文。"
                "仅当用户在消息里给出了完整的 http(s) URL 时调用；不要自己编 URL。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "以 http:// 或 https:// 开头的完整地址"}
                },
                "required": ["url"],
            },
        },
    },
]

REGISTRY = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_handbook": search_handbook,
    "get_weather": get_weather,
    "fetch_url": fetch_url,
}

# schema 里声明过的参数名。用来丢掉模型臆造出来的字段（官方文档明说它会这么干）。
ALLOWED_ARGS = {
    t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOLS
}


# ================================================================ 3. 执行器
def parse_arguments(raw: str):
    """arguments 是字符串，要解析成 dict；解析失败把错误告诉模型，而不是自己吞掉。"""
    if not raw:
        return {}, None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"parameters 不是合法 JSON（{e}）"
    if not isinstance(data, dict):
        return {}, f"parameters 必须是 JSON 对象，实际是 {type(data).__name__}"
    return data, None


def execute_tool(name: str, args: dict) -> dict:
    """调用工具。任何异常都变成结构化结果返回，绝不把异常抛出去。

    为什么？抛异常会打断整个循环，用户看到一个 500；
    而把「失败原因 + 可选的下一步」回填给模型，它有机会换参数重试、换工具、或老实说拿不到。
    这是 Agent 能自愈的前提，也是「能处理异常的工具循环」的字面意思。
    """
    fn = REGISTRY.get(name) or REGISTRY_EXTRA.get(name)
    if fn is None:
        return {"error": f"没有名为 {name} 的工具", "available": sorted(all_tool_names())}

    allowed = ALLOWED_ARGS.get(name, set())
    unknown = {k: v for k, v in args.items() if k not in allowed}
    clean = {k: v for k, v in args.items() if k in allowed}

    try:
        result = fn(**clean)
    except TypeError as e:
        # 参数名对不上 / 缺必填参数 —— 把正确的参数名告诉它，比 traceback 有用得多
        return {
            "error": f"参数不匹配：{e}",
            "hint": f"这个工具的参数名是 {sorted(allowed)}",
        }
    except Exception as e:  # noqa: BLE001
        return {
            "error": f"{type(e).__name__}: {e}",
            "hint": "检查参数格式后重试；如果同样的调用已经失败过，换个工具或直接说明拿不到。",
        }

    if unknown:
        result["ignored_args"] = unknown
    return result


# 实验用的坏工具（description 写了等于没写），单独放，不污染正式清单。
REGISTRY_EXTRA = {}


def all_tool_names():
    return list(REGISTRY) + list(REGISTRY_EXTRA)


# ================================================================ 4. 批量执行
def run_batch(tool_calls, timeout: float = TOOL_TIMEOUT):
    """并发执行一批 tool_calls，返回 [(tc, result)]，顺序与输入一致。

    为什么并发：这些工具几乎都是 IO 等待（网络、磁盘），串行 3 个 1.2s 的工具要 3.6s，
    并发只要 1.2s。计算型工具并发没有收益（受 GIL 限制）。

    为什么返回顺序要和输入一致：tool 消息的顺序必须稳定可复现，
    否则同一句话跑两次 messages 对不上，出了问题没法查。

    注意：有副作用（转账、写库）或有依赖（先写后读）的工具不能并发，
    那种情况要么串行，要么在工具内部加锁。
    """
    def run_one(tc):
        args, err = parse_arguments(tc.function.arguments)
        if err:
            return {"error": err, "hint": "只输出合法 JSON 对象，不要加注释、不要包 markdown"}
        return execute_tool(tc.function.name, args)

    # 注意：即使只有一个工具也走线程池。
    # 如果这里图省事直接 run_one(tc)，那个工具就没有超时保护了 —— 一个卡死的接口能拖住整个循环。
    pool = ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(tool_calls)))
    try:
        futures = [pool.submit(run_one, tc) for tc in tool_calls]
        done, not_done = wait(futures, timeout=timeout)   # 整批共用一个 deadline
        outcomes = []
        for tc, fut in zip(tool_calls, futures):
            if fut in not_done:
                outcomes.append((tc, {
                    "error": f"TimeoutError: {tc.function.name} 超过 {timeout:.0f}s 未返回，已放弃",
                    "hint": "这个工具暂时不可用。换一个工具，或直接基于已有信息回答并说明没拿到。",
                }))
                continue
            try:
                outcomes.append((tc, fut.result()))
            except Exception as e:  # noqa: BLE001
                outcomes.append((tc, {"error": f"{type(e).__name__}: {e}", "hint": "检查参数后重试"}))
        return outcomes
    finally:
        # wait=False：不等那些还没跑完的线程，否则超时就白设了
        pool.shutdown(wait=False, cancel_futures=True)


# ================================================================ 5. 主循环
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
    """把 messages 打成一张表：谁在第几条、带着哪个 tool_call_id、申请了哪些 call。"""
    print(f"\n--- 第 {step} 轮 --- 共 {len(messages)} 条")
    for i, m in enumerate(messages):
        ids = ",".join(tc["id"][-6:] for tc in m.get("tool_calls", []))
        tcid = str(m.get("tool_call_id", ""))[-6:]
        preview = str(m.get("content") or "").replace("\n", " ")[:26]
        print(f"  [{i}] {m['role']:<9} tcid={tcid:<7} calls={ids:<14} {preview!r}")


def run_agent(question: str, max_steps: int = 6, verbose: bool = True, tools=None) -> str:
    tools = tools or TOOLS
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    last_sig, repeats = None, 0

    for step in range(1, max_steps + 1):
        if verbose:
            dump(step, messages)

        msg = chat(messages, tools=tools)

        if not msg.tool_calls:                      # 没有申请 → 它说完了
            return text_of(msg)

        messages.append(as_assistant(msg))          # 申请先入账（少这条 → 下一轮 400）

        # ---- 防死循环：连续 3 轮申请一模一样的动作，直接掐掉 ----
        sig = json.dumps(
            [[tc.function.name, tc.function.arguments] for tc in msg.tool_calls],
            ensure_ascii=False,
            sort_keys=True,
        )
        if sig == last_sig:
            repeats += 1
        else:
            last_sig, repeats = sig, 1
        if repeats >= 3:
            if verbose:
                print(f"[中断] 连续 {repeats} 轮申请完全相同的动作，判定死循环")
            return "已中断：模型连续 3 轮申请相同的工具动作（防死循环）"

        # ---- 并发执行整批，按原顺序拿回结果 ----
        t0 = time.time()
        outcomes = run_batch(msg.tool_calls)
        elapsed = time.time() - t0

        for tc, result in outcomes:
            args, _ = parse_arguments(tc.function.arguments)
            if verbose:
                print(f"[行动] {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
                print(f"[观察] {json.dumps(result, ensure_ascii=False)[:150]}")
            messages.append(as_tool(tc.id, result))

        if verbose:
            print(f"[批量] {len(outcomes)} 个工具，总耗时 {elapsed:.2f}s")

    return f"超过最大步数 {max_steps}，已中断"


# ================================================================ 6. 用例
# 实验用：一个 description 故意写模糊的坏工具。
# 它和 search_handbook / get_current_time 的职责重叠，模型会分不清该用谁。
VAGUE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_info",
        "description": "获取信息。",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "查询内容"}},
            "required": ["query"],
        },
    },
}


def get_info(query: str) -> dict:
    return {"note": "占位工具，没有真实数据源", "query": query}


REGISTRY_EXTRA["get_info"] = get_info
ALLOWED_ARGS["get_info"] = {"query"}

if __name__ == "__main__":
    cases = [
        ("并行：两个 1.2s 的工具，串行要 2.4s，并发应该 ≈1.2s",
         "北京和上海现在天气怎么样？"),
        ("超时：fetch_url 会卡 9 秒，超过 8 秒上限 → 回填 error 让模型自己改口",
         "帮我抓一下 https://example.com 的正文。"),
        ("多工具：一句话里三种需求，应该分别命中三个工具",
         "现在几点？北京天气如何？再帮我算 1234 * 5678。"),
    ]

    for title, question in cases:
        print("=" * 66)
        print(title)
        print("=" * 66)
        print(f"问：{question}")
        answer = run_agent(question)
        print(f"\n答：{answer}\n")

    print("=" * 66)
    print("实验：把 VAGUE_TOOL 塞进去，看 description 写了等于没写会怎样")
    print("=" * 66)
    print("问：帮我查一下 LangGraph 是什么（正确应该调 search_handbook）")
    answer = run_agent("帮我查一下 LangGraph 是什么", tools=TOOLS + [VAGUE_TOOL])
    print(f"\n答：{answer}\n")

    print("=" * 66)
    print("过 W2 自检三问（不看代码答）：")
    print("  1. 为什么 assistant 那条 tool_calls 消息必须存回 messages？不存会怎样？")
    print("  2. 为什么 tool 消息一定要带 tool_call_id？填错会怎样？")
    print("  3. 一轮返回 2 个 tool_calls，要 append 几条消息？分别是什么角色？")
    print("=" * 66)
