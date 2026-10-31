"""s07 —— 阶段七：写一个 MCP server，让你的工具能被别人复用。

对应计划表：W7（2026-12-14 ~ 12-20）

安装：
    pip install mcp

跑法（这是 stdio 服务，直接运行会「卡住」等你输入，这是正常的）：
    python s07_mcp_server.py

怎么验证它真的能用，三种方式选一个：

  A. 官方调试器（最推荐）
       pip install "mcp[cli]"
       mcp dev s07_mcp_server.py
     会打开一个网页，可以手动点工具、看返回，还能看每次调用的 JSON-RPC 日志。

  B. 接进 Claude Desktop
     编辑配置文件（Windows: %APPDATA%\\Claude\\claude_desktop_config.json）：
     {
       "mcpServers": {
         "demo": {
           "command": "python",
           "args": ["D:/harness work/starter/s07_mcp_server.py"]
         }
       }
     }
     重启 Claude Desktop，问它「现在几点」，它会自动调你的工具。

  C. 自己写客户端
     from mcp import ClientSession, StdioServerParameters
     from mcp.client.stdio import stdio_client
     —— 见官方 SDK 的 README，20 行就能跑。

MCP 到底是什么（面试必问）：
    function calling 是「模型输出一个调用意图」的能力，
    MCP 是「工具怎么标准化地暴露给任意模型应用」的协议。
    类比：function calling 是「函数调用的语法」，MCP 是「USB 接口」。
    MCP 之前，每个 IDE / 每个 Agent 应用都要自己实现一遍工具接入；
    MCP 之后，工具写一次，所有支持 MCP 的宿主都能用。

三个原语：
    tools     —— 可执行的动作（模型决定调用）
    resources —— 可读取的数据（宿主决定放进上下文）
    prompts   —— 预置的提示词模板（用户主动选择）
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-agent-tools")

# ---------------------------------------------------------------- 工具


@mcp.tool()
def get_current_time() -> str:
    """获取当前的日期和时间（Asia/Shanghai）。用户问几号、几点、星期几时使用。"""
    import datetime

    now = datetime.datetime.now()
    weekdays = "一二三四五六日"
    return (
        f"{now.strftime('%Y-%m-%d %H:%M:%S')} "
        f"星期{weekdays[now.weekday()]}"
    )


@mcp.tool()
def calculate(expression: str) -> str:
    """计算数学表达式，支持 + - * / % **。

    Args:
        expression: 例如 "1234 * 5678" 或 "(3 + 4) ** 2"
    """
    import ast
    import operator

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("只支持数字和基本运算")

    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:  # noqa: BLE001
        # 注意：工具报错要返回可读文本，不要抛异常——
        # 让模型自己决定是改参数重试还是放弃。
        return f"计算失败：{e}"


@mcp.tool()
def search_handbook(keyword: str) -> str:
    """在《软件工程培养方案》里检索相关段落。问学分、实习、毕业要求时使用。

    Args:
        keyword: 检索关键词，例如 "学分" "实习" "毕业设计"
    """
    from s03_rag import Pipeline

    global _pipeline
    try:
        _pipeline
    except NameError:
        _pipeline = Pipeline(chunker="heading", hybrid=True, use_rrf=True)

    hits = _pipeline.retrieve(keyword, k=2)
    if not hits:
        return "没有找到相关内容。"
    return "\n---\n".join(text[:400] for _, text in hits)


# ---------------------------------------------------------------- 资源
# resources 和 tools 的区别：resource 是「数据」，宿主可以直接塞进上下文，
# 不需要模型先发起调用。


@mcp.resource("handbook://outline")
def handbook_outline() -> str:
    """返回培养方案的章节目录。"""
    import os
    import re

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "handbook.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return "\n".join(
        line for line in text.splitlines() if re.match(r"^#{1,3}\s", line)
    )


if __name__ == "__main__":
    # 默认 stdio 传输。部署成远程服务时改成：
    #   mcp.run(transport="streamable-http")
    mcp.run()
