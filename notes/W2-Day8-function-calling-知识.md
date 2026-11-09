# W2 · Day 8 知识笔记：Function Calling 到底发生了什么

> 计划表原文（11-09）：读 OpenAI / DeepSeek 的 function calling 文档；用 JSON Schema 定义 3 个工具；
> 观察模型返回的 `tool_calls` 结构。产出：3 个可用的工具定义。
>
> 记录原则同 W1：不抄文档。只写「机制 + 容易搞反的地方 + 代码里的证据」。

---

## 0. 今天只需要吃透三件事

| # | 要搞懂的 | 一句话检验 |
|---|---|---|
| 1 | 模型**不执行**函数 | 谁真正跑了 `calculate()`？ |
| 2 | `tools` 是**给模型看的说明书** | 改 description 会不会改变它选哪个工具？会 |
| 3 | `tool_calls` 是**请求**，`tool` 消息是**回执** | 回执上必须写哪个字段，模型才认得出这是哪一单？ |

其余（并行、失败回填、重复检测）是 day 10–11 的事，今天只要知道「存在」。

---

## 1. 心智模型：一次工具调用 = 三次 HTTP 请求

```
请求 1  messages=[system, user]
        └─ 模型回：content="", tool_calls=[{id:"call_0", name:"calculate",
                                            arguments:'{"expression":"1234 * 5678"}'}]
                          ↑ 注意 arguments 是字符串，不是 dict

请求 2  messages=[system, user, assistant(tool_calls), tool(tool_call_id=call_0, content="{...}")]
        └─ 模型回：content="1234 × 5678 = 7006652" ← 这次没有 tool_calls，循环结束

（如果模型还要调别的工具，请求 3、4 …… 继续）
```

**最容易被忽略的一句**：模型一轮可以吐**多个** `tool_calls`（数组），
但**每个都必须单独配一条 `tool` 消息**，靠 `tool_call_id` 一对一认领。

---

## 2. `tools` 定义解剖

```python
{
  "type": "function",
  "function": {
    "name": "calculate",                      # 只能 [a-zA-Z0-9_-]，≤128 字符，必须唯一
    "description": "计算数学表达式……",         # 决定模型「选不选 / 什么时候选」← 权重最大
    "parameters": {                           # JSON Schema 的一个子集
      "type": "object",
      "properties": {
        "expression": {
          "type": "string",
          "description": "要计算的表达式，例如 '1234 * 5678'"   # ← 字段级 description 同样影响填写质量
        }
      },
      "required": ["expression"]
    }
  }
}
```

**三条容易被忽略的事实**

1. **`required` 不是"必填提示"，是唯一约束**。不在 `required` 里的字段，模型可以合法地不填。
   你 `s02_tools.py` 里 `get_current_time` 的 `required: []` 就是「这个参数可有可无」。
2. **`description` 是 prompt，不是注释**。写「搜索互联网获取信息」和写「当需要 2024 年之后的
   实时新闻时用，不要用于常识问题」——模型的选择完全不同。**这是本周唯一能靠"改字"提升
   准确率的地方**，也是面试问「工具调用不准怎么办」的第一答案。
3. **`parameters` 只约束"形状"，不约束"语义"**。`{"expression": "帮我算一下"` 形状合法、
   语义非法。所以 `execute_tool` 里的 `try/except` 不是防御性编程，是**必需环节**。

   > **官方原话**（[Chat Completions API · `tool_calls.function.arguments`](https://api-docs.deepseek.com/api/create-chat-completion)）：
   >
   > "Note that the model does not always generate valid JSON, and may hallucinate parameters
   > not defined by your function schema. Validate the arguments in your code before calling
   > your function."
   >
   > 中文即：**模型并不总是生成有效的 JSON，并且可能会臆造出你函数模式中未定义的参数。
   > 在调用函数之前，请在代码中验证这些参数。**

   这句话是整节课最值钱的一行——**它把"参数校验"从"良好实践"升格成了"协议要求"**。
   面试问「工具调用怎么保证安全」，先背这句，再说你自己怎么做的。

---

## 3. `tool_calls` 返回结构解剖

```python
msg.tool_calls  # list[ChatCompletionMessageToolCall]，可能为空列表
# [
#   { "id": "call_0a1b2c",          ← 对账单号，全局唯一，必须原样回填
#     "type": "function",
#     "function": { "name": "calculate",
#                   "arguments": "{\"expression\": \"1234 * 5678\"}" } }  # ← 是 str
# ]
```

- `msg.content` 这时**通常是空字符串**。别以为模型没回答就是报错。
- `finish_reason == "tool_calls"` 是"要调工具"，`"stop"` 是"说完了"。
  用 `finish_reason` 判循环该不该继续，比用 `if not msg.tool_calls` 更贴协议规范
  （两者等价，但前者能顺手区分 `length` 截断和 `tool_calls`）。
- `arguments` **必须 `json.loads()` 之后再用**。你 `s02` 里解析失败回退 `{}` 是对的，
  但更好的做法是把解析错误**回填给模型**，让它知道「你刚才的 JSON 是坏的」。
  （官方原话见 §2 第 3 条：模型不总是生成有效 JSON，也可能臆造 schema 外的参数 → **先校验再执行**。）

---

## 4. `tool_call_id` 到底在干嘛（面试高频）

场景：模型一口气要了 3 个工具的结果。

```
assistant.tool_calls = [call_0, call_1, call_2]
```

如果你的 `tool` 消息不带 id，或者 3 条都填同一个 id，服务端**无法把结果对应到请求**，
轻则 400 报错，重则模型把"天气 24℃"当成"算出来的结果"继续推理——**它不会告诉你它搞错了**。

**一句话总结**：`tool_call_id` 是**回执上的单号**。没有单号，收银台不知道你在付哪一笔。

顺带：`assistant` 那条带 `tool_calls` 的消息**必须先 append 回 messages**，否则下一次请求
里出现一条"来路不明的 `tool` 消息"，直接 400（协议要求 `tool` 消息前面必须有对应的
assistant tool_calls 消息）。

---

## 5. DeepSeek 特有的约束（比 OpenAI 多几个坑）

| 约束 | 后果 / 对策 |
|---|---|
| `thinking: {"type":"disabled"}` 时才能用 `tool_choice="required"` 或指定具名函数 | 思考模式下这两个值 **400**，只能用 `auto` / `none` |
| 思考模式 + tools 时，上一轮 `reasoning_content` 要**原样回传** | 不传 → 400 |
| `temperature` 在思考模式下**被忽略**（不报错） | 表现为"调了没反应"，会浪费半小时排查 |
| `deepseek-flash` 非思考模式 `top_p` **固定 1.0**，传了也没用 | 别在 params_lab 里纠结 top_p 的效果 |
| `strict: true` 需要 `base_url="https://api.deepseek.com/beta"` | 且 object 里所有属性都必须进 `required`，并写 `additionalProperties: false` |
| Chat Completions **不支持**往历史中间插入 `tool_calls` | 想伪造一轮工具调用，得换 Anthropic / Responses API |

> ⚠️ 交接文档里写的「带 tools 会 400」需要打个补丁：按当前文档，思考模式**已经支持**
> tool calls（V3.2 起），400 只发生在 `tool_choice=required` / 具名指定时。
> 这条值得实测确认一次，否则会因为一个过时结论一直绕开思考模式。

**`strict` 模式的取舍**（知道有这回事就行，本周不用）：
开了之后 schema 一定被满足，代价是要去 `/beta`、schema 写法受限（`minLength`、`maxItems`
这类都不支持）。**非 strict 是默认，也是 90% 场景的选择**——靠 description 写清楚 +
代码里校验，比开 strict 更稳。

---

## 6. JSON Schema 最小可用子集（够写 3 个工具）

```python
# 字符串 + 举例（举例能显著提升填写准确率）
{"type": "string", "description": "城市名，例如 '广州'"}
# 枚举（把模型的选择空间收窄，比在 description 里写"只能是 A/B/C"可靠得多）
{"type": "string", "enum": ["day", "week", "month"]}
# 数字范围
{"type": "integer", "minimum": 1, "maximum": 50}
# 数组
{"type": "array", "items": {"type": "string"}}
# 嵌套对象
{"type": "object", "properties": {...}, "required": [...]}
```

**经验法则**：能用 `enum` 就别用自由文本；能举例就别只写抽象描述；
参数超过 4 个，通常说明这个工具该拆成两个。

---

## 7. 并行执行（知道概念，day 10–11 才写）

- **为什么能并行**：模型一轮返回的是 `tool_calls` **数组**，多个请求同时到齐；
  执行它们的是你，不是模型。
- **为什么值得并行**：搜索、HTTP、数据库都是 IO 密集，串行 3 次 3 秒 → 并发 1 秒。
  计算类工具并行没收益（GIL）。
- **什么时候不能并行**：有副作用、有顺序依赖（先写文件再读文件）、共享可变状态。
- **实现**：`concurrent.futures.ThreadPoolExecutor`，`submit` 拿 future 保顺序，
  或 `executor.map`。回填时**按 `tool_calls` 原顺序** append，不要按完成顺序。
- **坑**：某个工具抛异常时，其它 future 还在跑——要 `as_completed` + 超时，
  并把异常也变成结构化结果回填（和你 `execute_tool` 的思路一致）。

---

## 8. 今天动手的最小验收

1. 把 `s02_tools.py` 的 `TOOLS` 读一遍，能对着每一行说出「这行是给模型看的还是给 Python 看的」。
2. 跑 `python s02_tools.py`，在控制台找到这三样东西：
   - `[思考]` 后面是空的 → 正常，说明这一轮只有 tool_calls
   - `[行动] calculate({"expression": "..."})` → 你打印的
   - `[观察] {...}` → 你回填的
3. **加第 4 个工具，description 故意写模糊**（例如「处理文本」），然后把问题问得有点相关，
   观察模型是不是选错。这是本周唯一"故意制造 bug"的实验，比看十页文档有用。
4. 回答 s02 结尾的自检三问（不看代码答）。

---

## 9. 自检题（明天早上不看笔记答一遍）

1. `arguments` 是 dict 还是 str？为什么协议要这么设计？
2. 模型一轮返回 2 个 `tool_calls`，你要发几条 `tool` 消息？它们的 `tool_call_id` 分别是什么？
3. 不把 assistant 的 `tool_calls` 消息存回 messages，会发生什么？
4. `required: ["a"]` 里没有 `b`，模型给了 `b`，这算违约吗？
5. description 写得模糊会怎样？写得过细（把所有边界情况都列上）又会怎样？
6. 为什么 `tool_choice="required"` 在思考模式下会 400？

---

> 明天（day 9）：不用框架手写循环 → 把上面的「三次请求」变成 `for step in range(max_steps)`。
> 你已经有一份能跑的 `s02_tools.py`，明天不是从零写，是**读懂 + 改造**。
