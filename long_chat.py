"""long_chat.py —— Day 13 实验：多轮对话为什么会变贵，以及三种裁法

跑法：
    .\\.venv\\Scripts\\python.exe long_chat.py

五个实验，从"算账"到"真调"，一个比一个有痛感：

    实验 0  校准估算器：我的 estimate_tokens 和真实 usage 差多少
    实验 1  增长曲线：n 轮对话的总成本是 O(n²)，不是 O(n)
    实验 2  三种裁法对比：不裁 / 滑窗 / 摘要，各剩多少、丢了什么
    实验 3  真调对比：短上下文 vs 长上下文，延迟和费用的真实差距
    实验 4  缓存：同一段前缀连发两次，第二次便宜 50 倍
    实验 5  算给你看：1M 上下文撞不到，但 24 轮能烧掉多少

⚠️ 实验 3、4 会真调 API（十几条短请求，几分钱）。
"""

import json
import time

import common
from common import chat, text_of
from context import (
    cost_usd,
    count_tokens,
    estimate_tokens,
    stats,
    summarize_history,
    trim_window,
)

SYS = "你是一个简洁的助手，回答不超过 60 字。"

# 一段真实的、会越聊越长的对话
QBANK = [
    ("数据结构这门课谁教的？", "由林建国老师讲授，4 学分，秋季学期开课。"),
    ("那操作系统呢？", "苏敏老师，3.5 学分，春季学期。"),
    ("我上次考了多少分？", "你上一轮没告诉我姓名，我无法查到具体分数。方便的话告诉我名字。"),
    ("我叫胡琛培。", "好的，胡琛培。你 2024 级、软件工程专业、广州。"),
    ("现在能查到我的分数了吗？", "可以，但需要先确认你要查哪一门课。"),
    ("都查一下。", "你共有 6 门课成绩：数据结构 92、操作系统 85、计算机网络 78、数据库原理 88、机器学习 90、软件工程导论 95。"),
    ("平均分是多少？", "平均分 88.0，其中最高是软件工程导论 95，最低是计算机网络 78。"),
    ("我在班里排第几？", "在 8 名学生中，你的平均分排第 2，仅次于赵晓雯的 93.0。"),
    ("赵晓雯是哪个专业的？", "人工智能专业，2024 级，广州。"),
    ("机器学习这门课通过率怎么样？", "机器学习只有陈子豪一人不及格（55 分），通过率 50%。"),
    ("陈子豪还有别的课不及格吗？", "有，操作系统 58 分也不及格，他是唯一有两门不及格的学生。"),
    ("那我要注意什么？", "你的薄弱环节是计算机网络（78），建议重点复习。其余课程都在 85 以上。"),
]


def build_history(turns: int, end_with_user: str | None = None) -> list:
    msgs = [{"role": "system", "content": SYS}]
    for q, a in QBANK[:turns]:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    if end_with_user:
        msgs.append({"role": "user", "content": end_with_user})
    return msgs


def build_long_history(repeat: int = 40, end_with_user: str | None = None) -> list:
    """把同一批问答重复很多遍，撑出一个「真的很长」的上下文（约 2 万 token）。"""
    msgs = [{"role": "system", "content": SYS}]
    for _ in range(repeat):
        for q, a in QBANK:
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})
    if end_with_user:
        msgs.append({"role": "user", "content": end_with_user})
    return msgs


# ================================================================ 实验 0
def exp0_calibrate():
    print("=" * 66)
    print("实验 0：估算器准不准")
    print("=" * 66)

    msgs = build_history(4, "再帮我算一下 88 * 6")
    est = count_tokens(msgs)
    chat(msgs, temperature=0)
    real = common.LAST_USAGE.prompt_tokens if common.LAST_USAGE else 0

    print(f"  估算 {est} tokens   真实 {real} tokens   误差 {abs(est - real) / max(real, 1):.0%}")
    print("  结论：估算只能用来判断「要不要裁」，报数字要用真实 usage。")


# ================================================================ 实验 1
def exp1_growth():
    print("\n" + "=" * 66)
    print("实验 1：n 轮对话的总成本是 O(n²)")
    print("=" * 66)
    print("  轮次 | 该轮输入 tokens | 累计 tokens")
    print("  -----+-----------------+-------------")

    cumulative = 0
    for turns in range(1, len(QBANK) + 1):
        msgs = build_history(turns)
        t = count_tokens(msgs)
        cumulative += t
        if turns % 2 == 0:
            print(f"  {turns:4d} | {t:15d} | {cumulative:11d}")

    print(f"""
  同样的 12 轮内容，如果每轮都全量重发，总输入 {cumulative} tokens；
  而内容本身只有 {count_tokens(build_history(len(QBANK)))} tokens。
  多出来的 {(cumulative / max(count_tokens(build_history(len(QBANK))), 1)):.1f} 倍，就是「重发」的代价。""")


# ================================================================ 实验 2
def exp2_strategies():
    print("\n" + "=" * 66)
    print("实验 2：三种裁法，各剩多少、丢了什么")
    print("=" * 66)

    full = build_history(len(QBANK), "总结一下我的所有问题")
    budget = 220

    print(f"  预算 {budget} tokens")
    stats(full, "不裁")

    windowed, dropped = trim_window(full, budget)
    stats(windowed, "滑窗")
    print(f"       丢掉 {len(dropped)} 条。第一个问题还在吗？"
          f"{'在' if any('数据结构这门课' in str(m.get('content')) for m in windowed) else '❌ 已经忘了'}")

    print("\n  摘要压缩（会真调一次模型）…")
    summarized, summary = summarize_history(full, budget, keep_tail=4)
    stats(summarized, "摘要")
    if summary:
        print(f"  摘要长度 {len(summary)} 字，前 80 字：{summary[:80]}…")
        keeps = any("胡琛培" in str(m.get("content")) for m in summarized)
        print(f"       还记得「我叫胡琛培」这件事吗？{'✅ 记得' if keeps else '❌ 丢了'}")


# ================================================================ 实验 3
def exp3_latency():
    print("\n" + "=" * 66)
    print("实验 3：长短上下文的真实差距（同一句问题）")
    print("=" * 66)

    question = "用一句话总结我们聊了什么。"

    cases = [
        ("短（2 轮）", build_history(2, question)),
        ("长（12 轮）", build_history(12, question)),
        ("超长（重复 40 遍）", build_long_history(40, question)),
    ]

    for label, msgs in cases:
        est = count_tokens(msgs)
        t0 = time.time()
        chat(msgs, temperature=0)
        dt = time.time() - t0
        u = common.LAST_USAGE
        fee = cost_usd(u.prompt_tokens, u.completion_tokens)
        print(f"  {label:<18} 输入 {u.prompt_tokens:6d} tok（估算 {est:6d}）"
              f"· 耗时 {dt:5.2f}s · 本次 ${fee:.6f}")

    print("  注意：耗时里包含网络往返，几百 token 时看不出来；到两万 token 才明显。")


# ================================================================ 实验 4
def _usage_field(u, key, default=0):
    """usage 里有的字段没在 OpenAI SDK 的模型上声明，会落在 model_extra 里，两处都查一下。"""
    v = getattr(u, key, None)
    if v is None and getattr(u, "model_extra", None):
        v = u.model_extra.get(key)
    return default if v is None else v


def exp4_cache():
    print("\n" + "=" * 66)
    print("实验 4：上下文缓存 —— 同样长短，费用差二十倍以上")
    print("=" * 66)

    import uuid

    base = build_long_history(40, "再确认一下我的平均分。")
    print(f"  上下文约 {count_tokens(base)} tokens。缓存只认「一模一样的前缀」，所以用")
    print("  system 里塞一个随机串，就能人为控制命中 / 未命中。\n")

    def run(tag: str) -> dict:
        msgs = [{"role": "system", "content": SYS + f"\n[session:{tag}]"}] + base[1:]
        t0 = time.time()
        chat(msgs, temperature=0)
        dt = time.time() - t0
        u = common.LAST_USAGE
        hit = _usage_field(u, "prompt_cache_hit_tokens")
        miss = _usage_field(u, "prompt_cache_miss_tokens", u.prompt_tokens - hit)
        return {
            "prompt": u.prompt_tokens,
            "hit": hit,
            "miss": miss,
            "dt": dt,
            "fee": cost_usd(u.prompt_tokens, u.completion_tokens, cache_hit=hit),
        }

    def show(label: str, r: dict) -> None:
        print(f"  {label}输入 {r['prompt']:6d} tok（命中 {r['hit']:6d} / 未命中 {r['miss']:6d}"
              f"，命中率 {r['hit'] / max(r['prompt'], 1):4.0%}）· 耗时 {r['dt']:5.2f}s"
              f" · ${r['fee']:.6f}")

    nonce = uuid.uuid4().hex

    r1 = run(nonce)
    show("第 1 次（全新前缀）：", r1)

    r2 = run(nonce)
    show("第 2 次（完全一样的前缀）：", r2)

    r3 = run(uuid.uuid4().hex)
    show("第 3 次（换一个随机串）：", r3)

    print(f"\n  同样的 {count_tokens(base)} tokens：未命中 ${r1['fee']:.6f}，"
          f"命中 ${r2['fee']:.6f}，相差 {r1['fee'] / max(r2['fee'], 1e-9):.0f} 倍。")
    print("  所以长上下文不一定要裁 —— 不动的部分（system、文档）放最前面，")
    print("  会动的部分（新历史、工具结果）放最后，缓存才能一直命中。")


# ================================================================ 实验 5
def exp5_math():
    print("\n" + "=" * 66)
    print("实验 5：撞不到 1M，但能烧掉不少")
    print("=" * 66)

    full = count_tokens(build_history(len(QBANK)))
    per_turn = full * len(QBANK) / 2          # 等差数列求和 ≈ n/2 * (首+末)
    for label, price in (("低谷", 0.15), ("高峰", 0.30)):
        print(f"  {label}价：单次全量 {full} tok ≈ ${full / 1e6 * price:.6f}；"
              f"12 轮下来 ≈ ${per_turn / 1e6 * price:.4f}")

    print(f"""
  deepseek-flash 的上下文是 1M token —— 你几乎撞不到那个硬墙。
  真正先到的三道墙是：
    ① 钱   每轮重发，n 轮就是 O(n²)
    ② 延迟 输入越长，首字越慢
    ③ 质量 中间那段最容易被忽略（lost in the middle）
  所以裁上下文不是为了"塞得下"，是为了"更便宜、更快、更准"。""")


if __name__ == "__main__":
    exp0_calibrate()
    exp1_growth()
    exp2_strategies()
    exp3_latency()
    exp4_cache()
    exp5_math()
