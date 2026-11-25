"""tools_real.py —— 三个「真能干活」的工具

和 agent_loop.py 里的玩具工具不同，这三个都连真东西：

    1. web_search     → DeepSeek Search API（真联网，用你已有的 Key，不用另外注册）
    2. calculate      → 安全的算术求值（ast 白名单，绝不 eval 模型给的字串）
    3. query_sqlite   → 只读查询 data/demo.db（真 SQL，带注入与破坏防护）

被两处使用：
    · server.py 的 /chat/agent 接口（异步、带流式）
    · 你自己在命令行里单独测

单独测某个工具：
    .\\.venv\\Scripts\\python.exe -c "from tools_real import *; print(web_search('LangGraph 是什么'))"

⚠️ 三个工具都是**同步阻塞**的。在 async 服务里调用必须丢进线程
   （server.py 用的是 asyncio.to_thread），否则一次搜索会卡住整个事件循环。
"""

import ast
import json
import operator
import os
import re
import sqlite3
import urllib.error
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "demo.db")

# 单独跑本文件时也要能读到 .env（server.py 里已经 load 过一次，重复 load 无副作用）
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(BASE_DIR, ".env"))

BASE_URL = (os.getenv("LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
if BASE_URL.endswith("/v1"):
    BASE_URL = BASE_URL[: -len("/v1")]
API_KEY = os.getenv("LLM_API_KEY")

SEARCH_TIMEOUT = 15


# ================================================================ 1. 网页搜索
def web_search(query: str, count: int = 5) -> dict:
    """调 DeepSeek 的 Search API，返回结构化结果。

    为什么不用 requests：这机器上不一定装了，urllib 是标准库，少一个依赖。
    为什么返回 summary 而不是 content：summary 是给模型读的（600–800 字），
    content 是整个网页，塞进上下文会直接把预算烧光。
    """
    if not API_KEY:
        return {"error": "没读到 LLM_API_KEY，检查 .env"}

    query = (query or "").strip()
    if not query:
        return {"error": "query 不能为空"}

    body = json.dumps(
        {"query": query, "count": max(1, min(int(count), 10)), "need_content": False}
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{BASE_URL}/v1/tools/search",
        data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:200]
        return {"error": f"搜索接口返回 HTTP {e.code}", "detail": detail}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}

    items = data.get("results") or []
    if not items:
        return {"query": query, "count": 0, "results": [], "note": "没搜到结果，换个说法再试"}

    return {
        "query": query,
        "count": len(items),
        "results": [
            {
                "title": it.get("title", ""),
                "url": it.get("url", ""),
                "summary": (it.get("summary") or it.get("snippet") or "")[:600],
                "date": it.get("date"),
                "score": it.get("rerank_score"),
            }
            for it in items
        ],
    }


# ================================================================ 2. 计算器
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
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("只支持数字、+ - * / % ** 和括号")


def calculate(expression: str) -> dict:
    expr = (expression or "").strip()
    if not expr:
        return {"error": "expression 不能为空"}
    if len(expr) > 200:
        return {"error": "表达式太长（>200 字符），只做简单算术"}
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return {"error": f"表达式语法错误：{e}"}
    try:
        value = _eval(tree.body)
    except ZeroDivisionError:
        return {"error": "除数为 0"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    return {"expression": expr, "result": value}


# ================================================================ 3. SQLite 查询
SCHEMA = """
students(id INTEGER, name TEXT, major TEXT, grade TEXT, city TEXT)
courses(id INTEGER, name TEXT, teacher TEXT, credit REAL)
scores(student_id INTEGER, course_id INTEGER, score REAL, term TEXT)
"""

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|attach|detach|create|replace|pragma|vacuum|truncate)\b",
    re.I,
)


def query_sqlite(sql: str, limit: int = 50) -> dict:
    """只读查询。

    三道防线，缺一不可：
      ① 只允许 SELECT / WITH 开头，且不含任何写操作关键字
      ② 连接用 ?mode=ro，就算绕过了①，数据库层面也写不进去
      ③ 自动补 LIMIT，防止一条 SELECT * 把几万行灌进上下文

    真实的 Text-to-SQL 系统还要加：行级权限、查询超时、资源配额。
    """
    if not os.path.exists(DB_PATH):
        return {"error": "data/demo.db 不存在，先跑 python make_demo_db.py"}

    s = (sql or "").strip().rstrip(";").strip()
    if not s:
        return {"error": "sql 不能为空"}
    if len(s) > 2000:
        return {"error": "SQL 太长（>2000 字符）"}

    head = s.split(None, 1)[0].lower()
    if head not in ("select", "with"):
        return {"error": "只允许 SELECT / WITH 查询", "got": head}
    if _FORBIDDEN.search(s):
        return {"error": "禁止写操作（insert/update/delete/drop/...）", "sql": s}

    n = max(1, min(int(limit), 200))
    if not re.search(r"\blimit\b", s, re.I):
        s = f"{s} LIMIT {n}"

    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in conn.execute(s).fetchmany(n)]
        finally:
            conn.close()
    except sqlite3.Error as e:
        return {"error": f"SQL 执行失败：{e}", "sql": s, "schema": SCHEMA.strip()}

    return {"sql": s, "row_count": len(rows), "rows": rows}


# ================================================================ 工具描述
# description 一半是"干什么"，一半是"数据长什么样"。
# 把 schema 直接写进描述，模型写 SQL 的准确率会高得多 —— 它不用猜表名。

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索实时信息，返回标题、链接和摘要。"
                "适用于：新闻、版本发布、文档内容、你不确定的事实、需要来源的问题。"
                "不适用于：数学计算（用 calculate）、查本地数据库（用 query_sqlite）、"
                "以及纯常识问题（你自己就能答，不要搜）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索词，像在搜索引擎里输入的那样，2~6 个词最佳",
                    },
                    "count": {
                        "type": "integer",
                        "description": "返回几条结果，默认 5，最多 10",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "对算术表达式求值，支持 + - * / % ** 和括号。"
                "当用户要求精确计算，或需要把多个数字算一遍时调用。"
                "不要用它做日期推算、单位换算或统计。"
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
            "name": "query_sqlite",
            "description": (
                "对本地教学数据库执行**只读** SQL 查询，返回行数据。\n"
                "表结构：\n" + SCHEMA.strip() + "\n"
                "适用于：谁的平均分最高、某门课的通过率、某专业有哪些学生。\n"
                "只能写 SELECT / WITH，写操作会被拒绝。\n"
                "字段含义：scores.score 是百分制；scores.term 形如 '2025-秋'；"
                "students.grade 形如 '2024'。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "一条 SQLite SELECT 语句，可以用 JOIN、GROUP BY、聚合函数",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回多少行，默认 50",
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "required": ["sql"],
            },
        },
    },
]

REGISTRY = {
    "web_search": web_search,
    "calculate": calculate,
    "query_sqlite": query_sqlite,
}

ALLOWED_ARGS = {
    t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOLS
}


def execute_tool(name: str, args: dict) -> dict:
    """统一的执行入口：未知工具、参数不匹配、内部异常，全部变成结构化 error。"""
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"没有名为 {name} 的工具", "available": sorted(REGISTRY)}

    clean = {k: v for k, v in (args or {}).items() if k in ALLOWED_ARGS[name]}
    dropped = [k for k in (args or {}) if k not in ALLOWED_ARGS[name]]

    try:
        result = fn(**clean)
    except TypeError as e:
        return {
            "error": f"参数不匹配：{e}",
            "hint": f"{name} 的参数名是 {sorted(ALLOWED_ARGS[name])}",
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "hint": "换个参数或换个工具再试"}

    if dropped:
        result["_dropped_args"] = dropped
    return result


if __name__ == "__main__":
    print("--- web_search ---")
    print(json.dumps(web_search("DeepSeek 最新模型", 3), ensure_ascii=False, indent=2)[:800])
    print("\n--- calculate ---")
    print(calculate("(1234 * 5678) / 100"))
    print("\n--- query_sqlite ---")
    print(json.dumps(query_sqlite("SELECT name, major FROM students LIMIT 3"), ensure_ascii=False, indent=2))
