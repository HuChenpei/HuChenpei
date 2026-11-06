"""chat_loop.py —— 多轮对话：模型没有记忆，记忆是你自己维护的。

这是 W1 第二天的核心内容，也是整个 Agent 最基础的一块：
所谓"状态管理"，起点就是这个 history 列表。

跑法（在 starter 目录下）：
    .venv\\Scripts\\python.exe chat_loop.py

输入 exit 退出。

你会亲眼看到三件事：
    1. 每说一句话，history 就多两条（你的 + 模型的）
    2. 输入 token 越滚越大 —— 因为每轮都把全部历史重发一遍
    3. 超过上限后，最早的对话被丢掉 —— 模型就"忘记"了
"""

import common
from common import MODEL

# 保留最近多少条消息（不含 system）
MAX_MESSAGES = 8

STREAM_TEXT = ""
STREAM_USAGE = None


def estimate_tokens(messages):
    """粗估 token 数：中文大约 1 字 ≈ 0.6~1 token，这里用 2 字符 ≈ 1 token 估。

    真实数字看每次调用打印的 [用量]。
    """
    return sum(len(m.get("content") or "") for m in messages) // 2


def trim(history, keep=MAX_MESSAGES):
    """滑窗裁剪：system 永远保留，其余只留最近 keep 条。

    为什么必须裁剪？
      上下文窗口有限，而且每一轮都要为全部历史付费。
      不裁的话，聊到第 50 轮时，光输入就上万 token。
    """
    system = [m for m in history if m["role"] == "system"]
    rest = [m for m in history if m["role"] != "system"]

    if len(rest) <= keep:
        return history

    dropped = len(rest) - keep
    print(f"    [裁剪] 上下文超限，丢掉最早 {dropped} 条消息")
    return system + rest[-keep:]


def stream_text(history, temperature=0.2):
    """流式发请求：边收边 yield 片段；结束后把全文和本轮用量存到模块级变量。"""
    global STREAM_TEXT, STREAM_USAGE
    STREAM_TEXT = ""
    STREAM_USAGE = None

    stream = common.client.chat.completions.create(
        model=MODEL,
        messages=history,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"thinking": {"type": "disabled"}},
    )

    full_text = ""
    usage = None

    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta is not None and delta.content:
            full_text += delta.content
            yield delta.content

    STREAM_TEXT = full_text
    STREAM_USAGE = usage


def main():
    history = [
        {"role": "system", "content": "你是一个简洁的技术助手，回答不超过 50 字。"}
    ]
    total_cost = 0.0
    turn = 0

    print("=" * 58)
    print(f"模型：{MODEL}    输入 exit 退出")
    print("试试这样问：")
    print("  1. 我叫 Hu，请记住")
    print("  2. 我叫什么？        ← 看它记不记得")
    print("  3. 再聊几句，然后重复问「我叫什么？」 ← 看它什么时候忘")
    print("=" * 58)

    while True:
        try:
            question = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        turn += 1

        # ① 先把你的话追加进历史
        history.append({"role": "user", "content": question})

        # ② 检查要不要裁剪
        history = trim(history)

        # ③ 把整个 history 流式发出去，边收边打印 —— 模型能"记得"，全靠这一步
        print("AI > ", end="", flush=True)
        for piece in stream_text(history):
            print(piece, end="", flush=True)
        print()

        # ④ 把模型的完整回答追加进历史，下一轮它才"记得"自己说过什么
        history.append({"role": "assistant", "content": STREAM_TEXT})

        if STREAM_USAGE:
            total_cost += common.cost_of(STREAM_USAGE)

        print(
            f"    [状态] 第 {turn} 轮 · 历史 {len(history)} 条 · "
            f"约 {estimate_tokens(history)} token · 累计 ¥{total_cost:.4f}"
        )

    print("\n" + "=" * 58)
    print(f"对话结束。共 {turn} 轮，累计花费 ¥{total_cost:.4f}")
    print("=" * 58)

    # TODO(必须) 把 trim() 换成「摘要压缩」：
    #   当历史超过上限时，让模型把最早的一批消息总结成一段话，
    #   用一条 assistant 消息代替它们。
    #   对比一下：滑窗会直接丢失信息，摘要能保住大意，但会引入失真。
    #   这就是"上下文工程"的第一个真实取舍。
    #
    # TODO(加餐) 换成"检索式记忆"：
    #   把每轮对话存进列表，用关键词/向量找出和当前问题最相关的 3 轮，
    #   只把那 3 轮拼进 messages。这样聊 100 轮也不会爆。


if __name__ == "__main__":
    main()
