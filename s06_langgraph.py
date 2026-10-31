"""s06 —— 阶段六：把 s02 那个 while 循环，改成图（LangGraph）。

对应计划表：W6（2026-12-07 ~ 12-13）

安装：
    pip install langgraph

跑法：
    python s06_langgraph.py

为什么要换成图？
    手写 while 循环，加一个功能就要改一次主循环：
      加重试 → 改循环
      加人工确认 → 改循环
      加一个审核节点 → 改循环
      加持久化 → 改循环
    循环会越来越丑。图把「谁在什么条件下走到谁」显式画出来，
    加节点只需要 add_node + 加一条边。

核心概念（面试必问）：
    State    —— 一个字典，在节点之间传递，每个节点返回「要更新的字段」
    Node     —— 一个函数，输入 State，输出 局部更新
    Edge     —— 固定流向
    Conditional Edge —— 函数返回字符串，决定走哪条边
    Checkpoint —— 每步之后把 State 存下来，可中断、可恢复、可回放

重点看 should_continue 这个函数：它就是「循环终止条件」的图化表达。
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common import chat, text_of
from s02_tools import TOOLS, execute_tool

MAX_STEPS = 8


class AgentState(TypedDict):
    messages: list      # 完整消息历史
    steps: int          # 已经走了几轮


# ---------------------------------------------------------------- 节点：模型
def agent_node(state: AgentState):
    msg = chat(state["messages"], tools=TOOLS)

    assistant_msg = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]

    return {"messages": state["messages"] + [assistant_msg], "steps": state["steps"] + 1}


# ---------------------------------------------------------------- 节点：工具
def tools_node(state: AgentState):
    last = state["messages"][-1]
    new_messages = []

    for tc in last.get("tool_calls", []):
        name = tc["function"]["name"]
        try:
            args = __import__("json").loads(tc["function"]["arguments"] or "{}")
        except Exception:  # noqa: BLE001
            args = {}

        print(f"  [执行工具] {name}({args})")
        result = execute_tool(name, args)
        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": __import__("json").dumps(result, ensure_ascii=False),
            }
        )

    return {"messages": state["messages"] + new_messages}


# ---------------------------------------------------------------- 条件边
def should_continue(state: AgentState):
    if state["steps"] >= MAX_STEPS:
        print(f"  [熔断] 已达最大步数 {MAX_STEPS}")
        return END
    last = state["messages"][-1]
    if last.get("tool_calls"):
        return "tools"
    return END


# ---------------------------------------------------------------- 组装图
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)

    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")   # 工具执行完必须回到 agent

    return g.compile()


def run(question):
    app = build_graph()
    init = {
        "messages": [
            {"role": "system", "content": "你会使用工具。需要外部信息或计算时必须调用工具。"},
            {"role": "user", "content": question},
        ],
        "steps": 0,
    }
    result = app.invoke(init, {"recursion_limit": 30})
    return text_of(result["messages"][-1]) if hasattr(result["messages"][-1], "content") else result["messages"][-1].get("content", "")


if __name__ == "__main__":
    print("=" * 66)
    print("LangGraph 版 Agent")
    print("=" * 66)
    print(run("现在几点？算一下 8888 * 6666 是多少。"))

    print("\n" + "=" * 66)
    print("TODO(必须) 三个递进练习，做完就是简历上的「多节点 Agent」：")
    print()
    print("  1. 加持久化：用 MemorySaver 做 checkpointer，")
    print("     from langgraph.checkpoint.memory import MemorySaver")
    print("     app = g.compile(checkpointer=MemorySaver())")
    print("     然后 app.invoke(init, {'configurable': {'thread_id': 't1'}})，")
    print("     跑第二轮时只传新消息，看它能不能记住上一轮。")
    print()
    print("  2. 加人工确认节点：在危险工具（比如写文件、发邮件）之前插一个")
    print("     interrupt(['approve'])，用 Command(resume='yes') 恢复。")
    print("     这就是 human-in-the-loop。")
    print()
    print("  3. 加 critic 节点：在 agent 输出 Final Answer 之后，")
    print("     再过一个「检查答案是否被工具结果支撑」的节点，")
    print("     不通过就带反馈回到 agent 重写。这是你简历里最值钱的架构。")
    print()
    print("做完这三个，你就有了一个「多节点 + 有记忆 + 有人审 + 有自检」的 Agent，")
    print("而不是一个只会调 API 的 demo。")
    print("=" * 66)
