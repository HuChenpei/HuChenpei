"""hello_llm.py —— 你的第一个 chat completion。

这是整个 Agent 的地基。后面所有东西（RAG、工具调用、多 Agent）
都是从这 5 行代码长出来的。

跑法（在 starter 目录下）：
    .venv\\Scripts\\python.exe hello_llm.py
"""

from common import MODEL, client

# ============================================================
# 第 1 部分：messages —— 你要传给模型的"全部记忆"
#
# 模型不记得任何东西。你每次调用，它都是失忆的。
# 所谓"多轮对话"，就是你每次把历史消息完整再传一遍。
#
# 三种角色：
#   system    —— 设定人设和规则（最高优先级，用户看不到）
#   user      —— 用户说的话
#   assistant —— 模型之前说过的话（多轮时要传回去）
# ============================================================
messages = [
    {"role": "system", "content": "你是一个面向大学生的技术导师，回答控制在 60 字以内。"},
    {"role": "user", "content": "用一句话解释什么是 API。"},
    {"role": "assistant", "content": "API 是软件间的接口约定。"},
    {"role": "user",   "content": "刚才那句话里，主语是什么？"},
]

# ============================================================
# 第 2 部分：发请求
#
# model      —— 用哪个模型
# messages   —— 上面那个数组
# extra_body —— DeepSeek V4 专属：关掉"思考模式"，
#               否则它会先默默推理一大段再回答，慢且贵
# ============================================================
resp = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    extra_body={"thinking": {"type": "disabled"}},
)

# ============================================================
# 第 3 部分：从响应里取答案
#
# 响应结构是固定的三层：
#   resp.choices[0].message.content   ← 你要的文字
#   resp.usage                        ← 花了多少 token
#   resp.id                           ← 这次请求的唯一编号
# ============================================================
print("=" * 55)
print("模型回答：")
print(resp.choices[0].message.content)
print("=" * 55)

print(f"\n用了 {resp.usage.prompt_tokens} 个输入 token，"
      f"{resp.usage.completion_tokens} 个输出 token")
print(f"结束原因：{resp.choices[0].finish_reason}")
print(f"请求编号：{resp.id}")

# 想知道响应里还有什么？把下面这行的注释去掉，看完整结构：
# print(resp.model_dump_json(indent=2))
