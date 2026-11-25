"""context.py —— 上下文计量与裁剪（Day 13 的核心工具）

三个概念先说清，否则代码会写得莫名其妙：

1. **上下文是每轮重发的**。第 10 轮请求会带上第 1~9 轮的全文，
   所以 n 轮对话的总 token 成本是 O(n²)，不是 O(n)。
2. **硬上限几乎撞不到**。deepseek-flash 的上下文是 1M token，
   真正先到的是**钱的上限**和**延迟的上限**。
3. **裁剪有硬约束**：assistant 的 tool_calls 和随后的 tool 消息必须成对存在，
   从中间切开 → 服务端直接 400。所以裁剪点只能落在 `user` 消息之前。

本文件提供：
    estimate_tokens()   粗估 token（不用装 tokenizer）
    count_tokens()      估一段 messages 的总量
    stats()             打印构成（各角色占多少）
    check_pairs()       断言 tool_calls / tool 消息成对，裁剪后必调
    trim_window()       策略一：滑窗，丢掉最早的若干轮
    summarize_history() 策略二：摘要压缩，把老对话用模型压成一段话
"""

import json

from common import chat, text_of

# 摘要压缩用的提示词。要点：只留事实、数字、结论，丢掉寒暄。
SUMMARIZE_PROMPT = (
    "把下面这段对话压缩成不超过 200 字的事实清单。\n"
    "只保留：用户的目标、已经确认的事实与数字、做出的决定、未解决的问题。\n"
    "丢掉：寒暄、重复、模型的推理过程。\n"
    "用「- 」开头的短句逐条写，不要写开场白。\n\n"
    "=== 对话开始 ===\n"
)


# ================================================================ 计量
def estimate_tokens(text: str) -> int:
    """粗估 token 数。

    为什么不装 tiktoken：那要下载 BPE 词表，而且 DeepSeek 的切分和它不完全一样。
    这里用经验系数：汉字 ≈ 0.7 token，ASCII ≈ 4 字符 1 token。
    系数是用 long_chat.py 实验 0 反推出来的（拿真实 usage 校准估算器），
    误差能压到 10% 以内，够用来判断「要不要裁」。
    """
    if not text:
        return 0
    han = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - han
    return int(han * 0.7 + other / 4) + 1


def count_tokens(messages: list) -> int:
    """估一整段 messages。每条消息有固定开销（role、分隔符），按 3 token 算。"""
    total = 0
    for m in messages:
        total += 3
        total += estimate_tokens(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            total += estimate_tokens(json.dumps(tc.get("function", {}), ensure_ascii=False))
    return total


def stats(messages: list, label: str = "") -> dict:
    by_role = {}
    for m in messages:
        r = m.get("role", "?")
        by_role[r] = by_role.get(r, 0) + 1
    info = {
        "messages": len(messages),
        "tokens": count_tokens(messages),
        "by_role": by_role,
    }
    if label:
        print(f"  [{label}] {info['messages']} 条 / 约 {info['tokens']} tokens / {by_role}")
    return info


# ================================================================ 完整性校验
def check_pairs(messages: list) -> None:
    """断言每个 tool 消息都能找到它对应的 assistant tool_calls，反之亦然。

    为什么必须有这个函数：裁剪代码写错，最常见的结果不是"少了几轮"，
    而是把 assistant(tool_calls) 和 tool 拆到了两边，然后下一次请求 400。
    与其线上炸，不如裁完当场断言。
    """
    pending = set()   # 还没收到回执的 tool_call_id

    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                pending.add(tc["id"])
        elif role == "tool":
            tcid = m.get("tool_call_id")
            if tcid not in pending:
                raise ValueError(f"第 {i} 条 tool 消息的 id={tcid} 找不到对应的 assistant 请求")
            pending.discard(tcid)

    if pending:
        raise ValueError(f"这些 tool_call_id 没有回执（被裁掉了？）：{sorted(pending)}")


# ================================================================ 策略一：滑窗
def _head_and_body(messages: list):
    if messages and messages[0].get("role") == "system":
        return messages[:1], messages[1:]
    return [], messages


def trim_window(messages: list, budget: int):
    """滑窗：保留 system + 最近若干轮，从最早的 `user` 之前整段切掉。

    为什么只切在 user 之前：那样切点后面一定是一个完整的回合，
    assistant/tool 的配对不可能被劈开。这是最简单也最安全的切法。

    返回 (新 messages, 被丢掉的部分)。
    """
    if count_tokens(messages) <= budget:
        return messages, []

    head, body = _head_and_body(messages)
    cut_points = [i for i, m in enumerate(body) if m.get("role") == "user"]

    # 从最早的可能切点往后试，找到第一个能塞进预算的
    for i in cut_points:
        candidate = head + body[i:]
        if count_tokens(candidate) <= budget:
            return candidate, body[:i]

    # 连最后一条 user 都塞不下：只能保留最后一条 user，其余全丢
    if cut_points:
        i = cut_points[-1]
        return head + body[i:], body[:i]
    return head, body


# ================================================================ 策略二：摘要
def _flatten(messages: list) -> str:
    """把消息压成纯文本，给摘要模型看。工具结果只留前 200 字，别把预算又烧回去。"""
    lines = []
    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role == "tool":
            lines.append(f"[工具结果] {content[:200]}")
        elif role == "assistant" and m.get("tool_calls"):
            names = ", ".join(tc["function"]["name"] for tc in m["tool_calls"])
            lines.append(f"助手：调用工具 {names}")
        elif content:
            lines.append(f"{'用户' if role == 'user' else '助手'}：{content}")
    return "\n".join(lines)


def summarize_history(messages: list, budget: int, keep_tail: int = 6, verbose: bool = True):
    """摘要压缩：把较早的对话用模型压成一段「前情摘要」，塞进 system。

    和滑窗的区别：
        滑窗  → 丢掉的信息**永久消失**，模型真的忘了
        摘要  → 信息被**有损压缩**，还能记住「用户问过什么、结论是什么」

    代价：多一次模型调用（慢 + 贵），而且摘要本身也会出错。
    所以真实系统通常是**先滑窗，快塞满时再摘要一次**，不是每轮都摘要。

    返回 (新 messages, 摘要文本 or None)。
    """
    if count_tokens(messages) <= budget:
        return messages, None

    head, body = _head_and_body(messages)
    if len(body) <= keep_tail:
        keep_tail = max(1, len(body) // 2)

    old, recent = body[:-keep_tail], body[-keep_tail:]

    # 把 old 的尾巴修到安全边界：不能以「只有 tool 没有 assistant」结尾
    while old and old[-1].get("role") == "tool":
        old = old[:-1]

    if not old:
        return messages, None

    raw = _flatten(old)
    if verbose:
        print(f"  [摘要] 压缩 {len(old)} 条（约 {count_tokens(old)} tokens）…")

    msg = chat([
        {"role": "system", "content": "你是一个对话压缩器，只输出事实清单，不输出任何解释。"},
        {"role": "user", "content": SUMMARIZE_PROMPT + raw + "\n=== 对话结束 ==="},
    ], temperature=0)

    summary = text_of(msg).strip()

    base = head[0]["content"] if head else ""
    new_system = (
        base
        + "\n\n【前情摘要（较早的对话已被压缩）】\n"
        + summary
        + "\n\n请把上面的摘要当作已经发生过的事实，不要重复询问。"
    )

    new_messages = [{"role": "system", "content": new_system}] + recent
    check_pairs(new_messages)
    return new_messages, summary


# ================================================================ 成本
# deepseek-flash 定价（USD / 1M tokens）
# 低谷 = 高峰的一半；高峰时段为 UTC 01:00-04:00 与 06:00-10:00（工作日）
PRICE = {
    "in_hit": 0.003,     # 缓存命中的输入（低谷）—— 比 miss 便宜 50 倍
    "in_miss": 0.15,     # 缓存未命中
    "out": 0.6,
}


def cost_usd(prompt_tokens: int, completion_tokens: int, cache_hit: int = 0) -> float:
    miss = max(0, prompt_tokens - cache_hit)
    return (
        miss / 1_000_000 * PRICE["in_miss"]
        + cache_hit / 1_000_000 * PRICE["in_hit"]
        + completion_tokens / 1_000_000 * PRICE["out"]
    )
