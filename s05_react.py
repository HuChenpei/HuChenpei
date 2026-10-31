"""s05 —— 阶段五：用「纯文本」手写 ReAct，和 s02 对比着看。

对应计划表：W5（2026-11-30 ~ 12-06）

跑法：
    python s05_react.py

为什么已经有 s02 的 function calling，还要手写这个？
    因为 s02 是「模型原生支持工具调用」，模型直接输出结构化 JSON。
    ReAct 是「用 prompt 骗模型输出固定格式文本」，再自己解析。
    两者的差别是面试高频考点：
      - function calling：模型原生能力，格式稳定，并行调用方便，但依赖模型支持
      - prompt ReAct：任何模型都能用，可读性好（能看清思考过程），
        但解析脆弱、格式容易跑偏、token 消耗更大

    真实项目里 90% 用 function calling，但你必须知道 ReAct 长什么样，
    因为「思考过程可视化」和「反思重试」这些模式都是从它来的。

观察重点：
    跑的时候盯着 Thought / Action / Observation 三段，看模型是怎么
    「先想再动、看到结果再想」的。这就是 Agent 的最小闭环。
"""

import json
import re

from common import chat, text_of
from s02_tools import execute_tool

TOOL_DOC = """可用工具（每次只能用一个）：
- get_current_time: 获取当前时间。参数：{"timezone": "Asia/Shanghai"}
- calculate: 计算数学表达式。参数：{"expression": "12 * 34"}
- search_web: 搜索互联网。参数：{"query": "关键词"}"""

REACT_PROMPT = """你是一个会使用工具的助手。你必须严格按下面的格式思考，不要输出别的任何内容。

{TOOL_DOC}

回答格式（严格遵守，每次只输出一组 Thought/Action）：

Thought: 我需要先想清楚现在缺什么信息
Action: 工具名
Action Input: {{"参数名": "参数值"}}

拿到 Observation 后，你会继续下一轮 Thought。

当你已经有足够信息时，输出：

Thought: 我已经可以回答了
Final Answer: 给用户的最终答案

现在开始。

Question: {question}
{history}"""


def parse(text):
    """从模型输出里抠出 Thought / Action / Action Input / Final Answer。

    这就是 prompt ReAct 最脆弱的地方——模型经常不按格式来。
    TODO(必须) 加格式纠错：解析失败时，把「你格式错了，必须是 Thought/Action/Action Input」
      回填给模型，让它重写一次。最多重试 2 次。
    """
    final = re.search(r"Final Answer:\s*(.+)", text, re.S)
    if final:
        return {"type": "final", "answer": final.group(1).strip()}

    thought = re.search(r"Thought:\s*(.+?)(?=\nAction:|$)", text, re.S)
    action = re.search(r"Action:\s*([a-zA-Z_]+)", text)
    action_input = re.search(r"Action Input:\s*(\{.*?\})", text, re.S)

    if not action:
        return {"type": "error", "raw": text}

    args = {}
    if action_input:
        try:
            args = json.loads(action_input.group(1))
        except json.JSONDecodeError:
            return {"type": "error", "raw": text, "hint": "Action Input 不是合法 JSON"}

    return {
        "type": "action",
        "thought": (thought.group(1).strip() if thought else ""),
        "action": action.group(1),
        "args": args,
    }


def run_react(question, max_steps=6):
    history = ""
    for step in range(1, max_steps + 1):
        prompt = REACT_PROMPT.format(TOOL_DOC=TOOL_DOC, question=question, history=history)
        raw = text_of(chat([{"role": "user", "content": prompt}], temperature=0))
        parsed = parse(raw)

        print(f"\n--- 第 {step} 轮 ---")
        print(raw.strip())

        if parsed["type"] == "final":
            return parsed["answer"]

        if parsed["type"] == "error":
            print(f"[解析失败] 模型没按格式输出。原始内容：{parsed.get('raw', '')[:120]}")
            # TODO(必须) 这里应该把错误回填让模型重写，而不是直接放弃
            return "解析失败，循环终止"

        result = execute_tool(parsed["action"], parsed["args"])
        print(f"[执行] {parsed['action']}({json.dumps(parsed['args'], ensure_ascii=False)}) → "
              f"{json.dumps(result, ensure_ascii=False)[:150]}")

        history += f"\n{raw.strip()}\nObservation: {json.dumps(result, ensure_ascii=False)}\n"

        # TODO(必须) 加重复动作检测：连续 2 次相同 Action+Input 就中断
        # TODO(加餐) 加 Reflexion：失败后让模型写一段「上次为什么失败、下次怎么改」，
        #            存进 history 再重试，观察成功率变化

    return f"超过 {max_steps} 步，终止"


if __name__ == "__main__":
    print("=" * 66)
    print("ReAct 演示：模型先想，再调工具，看到结果再继续想")
    print("=" * 66)
    answer = run_react("现在几点？算一下我从现在到今晚 12 点还有多少分钟。")
    print("\n" + "=" * 66)
    print("最终答案：", answer)
    print("=" * 66)
    print("\n和 s02 对比，思考这三个问题：")
    print("  1. 同样的问题，谁的 token 花得多？为什么？")
    print("  2. 如果模型不输出 Action 那一行，s05 会怎样？s02 呢？")
    print("  3. 为什么真实项目更爱用 function calling？（提示：解析、并行、多语言）")
