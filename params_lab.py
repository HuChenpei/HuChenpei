"""params_lab.py —— 参数实验台：亲手验证 messages 结构和三个参数。

为什么要"亲手验证"，而不是看文档记住？
    因为面试问的不是"temperature 是什么"，而是"你调过吗？调到多少？为什么？"
    你只要亲手跑过这几个对比，这些话就说得出来。

跑法（在 starter 目录下，总共约 15 次调用，花费约 ¥0.003）：
    .venv\\Scripts\\python.exe params_lab.py

或者只跑某一个实验：
    .venv\\Scripts\\python.exe params_lab.py 1
"""

import sys

from common import MODEL, client

SEP = "-" * 60


def ask(messages, **kw):
    """直接调原始接口，这样才能完全控制参数。"""
    return client.chat.completions.create(
        model=MODEL,
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}},
        **kw,
    )


# =====================================================================
# 实验 1：system 到底是什么，权重有多高
# =====================================================================
def exp1_system():
    print(f"\n{'=' * 60}\n实验 1：system 的权重\n{'=' * 60}")
    question = "介绍一下你自己。"

    cases = [
        ("没有 system", []),
        ("正经 system", [{"role": "system", "content": "你是一名严谨的大学教授。"}]),
        ("反差 system", [{"role": "system", "content": "你是一个说话很冲的朋克青年。"}]),
    ]

    for name, sys_msgs in cases:
        messages = sys_msgs + [{"role": "user", "content": question}]
        resp = ask(messages, temperature=0.7)
        print(f"\n【{name}】")
        print(resp.choices[0].message.content[:120].replace("\n", " "))

    print(f"""
观察点：
  · 同一个问题，加了 system 之后语气、身份、用词全变了
  · system 是"最高优先级"：它比用户说的话更强势
  · 但它不是"绝对服从"——写得越具体，遵守度越高
""")


# =====================================================================
# 实验 2：assistant 消息不只是"历史"，还能当示范
# =====================================================================
def exp2_assistant():
    print(f"\n{'=' * 60}\n实验 2：assistant 消息的三个作用\n{'=' * 60}")

    # 作用一：多轮记忆
    print("\n【作用一：多轮记忆】")
    messages = [
        {"role": "user", "content": "我最喜欢的颜色是墨绿色。"},
        {"role": "assistant", "content": "好的，记下了。"},
        {"role": "user", "content": "我最喜欢什么颜色？"},
    ]
    print("→", ask(messages, temperature=0).choices[0].message.content[:80])

    # 作用二：示范格式（few-shot）—— 用 assistant 消息"教"它输出格式
    print("\n【作用二：用 assistant 示范格式】")
    messages = [
        {"role": "user", "content": "提取：张三，25岁，北京"},
        {"role": "assistant", "content": "姓名=张三 | 年龄=25 | 城市=北京"},
        {"role": "user", "content": "提取：李四，30岁，上海"},
    ]
    print("→", ask(messages, temperature=0).choices[0].message.content[:80])
    print("   ↑ 注意：它模仿了上面那条 assistant 的格式")

    # 作用三：伪造历史，让它"以为自己说过"
    print("\n【作用三：伪造历史（高级技巧）】")
    messages = [
        {"role": "user", "content": "帮我写一句 slogan"},
        {"role": "assistant", "content": "好的，我上一轮已经承诺过：只用四个字，且必须押韵。"},
        {"role": "user", "content": "那现在写吧"},
    ]
    print("→", ask(messages, temperature=0.7).choices[0].message.content[:80])
    print("""
观察点：
  · assistant 消息 = 模型"说过的话"，它自己完全相信
  · 所以你可以用它做 few-shot（教格式）、做角色扮演、甚至伪造承诺
  · 这也是 prompt 注入的原理之一：伪造一条 assistant 消息，就能左右它
""")


# =====================================================================
# 实验 3：temperature
# =====================================================================
def exp3_temperature():
    print(f"\n{'=' * 60}\n实验 3：temperature —— 同一问题跑两次看差异\n{'=' * 60}")
    question = [{"role": "user", "content": "用一句话给一家咖啡店起个名字，只要名字。"}]

    for temp in (0.0, 1.5):
        print(f"\n【temperature={temp}】")
        for i in range(3):
            text = ask(question, temperature=temp).choices[0].message.content
            print(f"  第{i + 1}次：{text.strip()[:40]}")

    print("""
观察点：
  · T=0 三次几乎一样（趋近贪心，每次选概率最高的词）
  · T=1.5 三次差别明显（分布被"拉平"，低概率词也有机会）
  · 所以：抽取/分类/要稳定复现 → T=0~0.3；创意/起名/头脑风暴 → T=0.8~1.5
  · 但 T=0 也不保证 100% 一致（浮点误差、批处理顺序），别在代码里依赖"完全相同"
""")


# =====================================================================
# 实验 4：max_tokens
# =====================================================================
def exp4_max_tokens():
    print(f"\n{'=' * 60}\n实验 4：max_tokens —— 硬上限，不是建议\n{'=' * 60}")
    question = [{"role": "user", "content": "用五句话介绍杭州。"}]

    for limit in (20, 200):
        resp = ask(question, temperature=0.3, max_tokens=limit)
        choice = resp.choices[0]
        print(f"\n【max_tokens={limit}】finish_reason = {choice.finish_reason}")
        print(f"  输出：{choice.message.content[:100]}")
        print(f"  实际输出 token：{resp.usage.completion_tokens}")

    print("""
观察点：
  · max_tokens=20 时 finish_reason 变成 "length"，句子被从中间砍断
  · 它是硬上限：不会"尽量说完"，就是到点停
  · 用途：① 控成本 ② 防跑飞 ③ 逼它简洁
  · 坑：设太小会得到半句话，JSON 会被截断成非法格式 → 解析直接崩
  · 生产里必须处理 finish_reason == "length"，否则用户会看到残缺回答
""")


# =====================================================================
# 实验 5：top_p
# =====================================================================
def exp5_top_p():
    print(f"\n{'=' * 60}\n实验 5：top_p —— 在这个模型上它其实不生效\n{'=' * 60}")
    question = [{"role": "user", "content": "随便说一个动物的名字，只要名字。"}]

    print("\n【top_p=0.1，temperature=1.2，跑 4 次】")
    for i in range(4):
        text = ask(question, temperature=1.2, top_p=0.1).choices[0].message.content
        print(f"  第{i + 1}次：{text.strip()[:20]}")

    print("""
观察点（重要）：
  · 如果 top_p=0.1 生效，候选词只剩概率最高的那一小撮，输出应该高度集中
  · 但实际仍然很发散 —— 因为它被忽略了

  查官方文档（Models & Pricing 页）会看到这句：
    deepseek-flash 的 top_p「只在思考模式生效，有效范围 0.95~1.0；
    非思考模式下固定为 1.0，你的值会被忽略」

  而我们在 common.py 里默认关掉了思考模式 —— 所以 top_p 无效。

  这个实验真正教你的不是 top_p 的定义，而是：
    ★ 参数不是永远有效的。换模型、换模式，同一个参数可能行为完全不同。★
    上线前一定要实测，不要相信"通常这样做"。
""")


EXPS = {
    "1": ("system 的权重", exp1_system),
    "2": ("assistant 的三个作用", exp2_assistant),
    "3": ("temperature", exp3_temperature),
    "4": ("max_tokens", exp4_max_tokens),
    "5": ("top_p", exp5_top_p),
}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    print(f"模型：{MODEL}")
    print("提醒：每个实验都是真调用，会花钱（总量约 ¥0.003，可以放心跑）")

    if which == "all":
        for key in EXPS:
            EXPS[key][1]()
    elif which in EXPS:
        EXPS[which][1]()
    else:
        print(f"没有实验 {which}，可选：{', '.join(EXPS)} 或 all")

    print(f"\n{'=' * 60}")
    print("做完这五个，Day 2 的第一件事（吃透 messages + 三个参数）就算过了。")
    print("第二件事（写硬化封装）在 llm_client.py 里。")
    print("=" * 60)
