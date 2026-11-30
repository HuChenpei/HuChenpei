# Function Calling 到底怎么工作的

> W2 收口笔记。11-09 到 11-15 这一周只学了一件事，但它是整个 Agent 的地基。
>
> 写法约定：**每个结论后面都要跟证据**（代码行号、实测数字、报错原文）。
> 没有证据的段落，说明那是"我以为"，不是"我知道"。

---

## 0. 一句话答案

**模型从来不执行函数。它只输出一段 JSON，说"请帮我调这个、参数是这些"；
真正执行的是你的代码，执行完再把结果作为一条消息塞回去，让它接着往下说。**

所谓 Agent，就是「你写循环 + 模型决定下一步调什么」。

最容易被搞反的地方：你以为 `calculate()` 是模型算的。
不是。模型只是写了一张"申请单"，算术是 `agent_loop.py:274` 那个 `execute_tool` 在你机器上跑的。

---

## 1. 四个角色，各负责一件事

| 角色 | 负责 | 不负责 |
|---|---|---|
| **模型** | 决定"要不要调、调哪个、参数填什么" | 执行、查数据库、联网 |
| **你的代码** | 执行工具、拼接消息、控制循环 | 决定调什么 |
| **工具** | 真正干活（搜索 / 算数 / SQL） | 知道自己在被谁调用 |
| **协议** | 规定三方怎么对话（`role=tool` 的格式） | 任何业务逻辑 |

这四个角色一旦混了，代码就会写成"我在 prompt 里描述工具，然后自己解析模型输出的自然语言"——
那是 2022 年的做法，现在有 `tools` 参数，不用猜。

---

## 2. 一次工具调用 = 两次 HTTP 请求（最少）

以 `agent_loop.py` 实测的 `现在几点？另外帮我算 1234 * 5678` 为例：

```
请求 1   messages = [system, user]
         └─ 模型返回：content="", tool_calls=[
                            {id:"call_00_YNfI...", function:{name:"get_current_time", arguments:"{}"}},
                            {id:"call_01_I6ND...", function:{name:"calculate", arguments:'{"expression":"1234 * 5678"}'}}
                        ]

         你的代码：执行两个工具 → 得到两份结果

请求 2   messages = [system, user,
                     assistant(tool_calls=[...两个...]),
                     tool(tool_call_id="call_00_YNfI...", content='{"time":"..."}'),
                     tool(tool_call_id="call_01_I6ND...", content='{"result":7006652}')]
         └─ 模型返回：content="现在是 2026-11-10 04:10:26……7006652"，没有 tool_calls → 循环结束
```

**两个请求，不是一次。** 这是全部复杂度的来源。

准确规则是「**工具轮数 + 1**」：

| 情况 | 请求次数 | 说明 |
|---|---|---|
| 不需要工具 | 1 | 它直接答，`finish_reason=stop` |
| **一轮工具调用**（1 个或多个并行） | **2** | 申请 → 回填 → 终答 |
| 连续两轮工具调用（看完结果还要再搜） | 3 | 申请 → 回填 → 再申请 → 再回填 → 终答 |
| n 轮 | **n + 1** | 最后一轮一定是"给答案"的那次 |

两个容易混的点：

1. **并行不增加请求数**。一轮里 3 个 `tool_calls` 仍然是 2 次请求——它们一起回来，你执行 3 次、append 3 条 `tool` 消息，再发**一次**请求。
2. **轮数由模型决定**。它看了工具结果觉得不够，就会再申请一轮，所以真实请求数是浮动的，工程上要用 `max_steps` 兜底。

---

## 3. 为什么"必须"多轮：模型没有未来信息

关键在时序：

```
t1  模型说话："我要调 calculate，参数是 1234*5678"
t2  你的代码才算出来 7006652
```

t2 发生在 t1 之后。**模型在 t1 那一刻不可能知道结果**，因为那个结果还不存在——
它存在你的数据库、你的时钟、你的网络里。

所以「申请 → 执行 → 回执 → 再问」这个往返，最少两轮。

**反过来说**：如果有人问"能不能一轮就调完"，答案是——只有当你在发请求前
已经把**所有可能用到的数据**都塞进 prompt 了，才可能。那就不叫 function calling，叫写死流程。
而"选哪个工具、传什么参数"这个决定必须由模型做，所以你必须等它先开口。

---

## 4. 数据结构：三样东西，逐字段

### 4.1 `tools`（你给模型的说明书）

```python
{
  "type": "function",
  "function": {
    "name": "calculate",                    # 只能 [a-zA-Z0-9_-]，≤128
    "description": "计算数学表达式……",       # 决定「选不选、什么时候选」← 权重最大
    "parameters": {                         # JSON Schema 子集
      "type": "object",
      "properties": {
        "expression": {"type": "string", "description": "例如 '1234 * 5678'"}
      },
      "required": ["expression"]
    }
  }
}
```

两个反直觉的事实：

1. **`required` 是唯一约束，不是提示**。没列进去的字段，模型可以合法地不填。
2. **`parameters` 只约束形状，不约束语义**。`{"expression": "帮我算一下"}` 形状完全合法，语义完全非法。

### 4.2 `tool_calls`（模型给你的申请单）

```python
msg.tool_calls   # list，可能为空列表（注意不是 None）
# [{ "id": "call_00_...",        ← 全局唯一，必须原样回填
#    "type": "function",
#    "function": { "name": "calculate",
#                  "arguments": "{\"expression\": \"1234 * 5678\"}" } }]   ← str，不是 dict
```

`msg.content` 这时候**通常是空字符串**。别以为"没内容"就是出错。

### 4.3 `tool` 消息（你的回执）

```python
{"role": "tool",
 "tool_call_id": "call_00_...",        # 单号，对账用
 "content": '{"expression": "1234 * 5678", "result": 7006652}'}   # 字符串
```

`content` 必须是字符串。传 dict 会 400——先把 `json.dumps` 做了。

---

## 5. `tool_call_id`：回执上的单号

模型一轮可以申请**多个**工具（上面请求 1 就是两个）。每个申请都要配一条回执，
靠 `id` 一一认领。

**不填 / 填错会怎样**，两种死法：

| 情况 | 报错 | 原因 |
|---|---|---|
| 回执的 `tool_call_id` 在历史里找不到 | 400 | 服务端无法把结果对应到任何申请 |
| `assistant` 那条 `tool_calls` 没 append 回 messages | 400 | 出现"来路不明的 tool 消息"——协议规定 `tool` 前面必须有对应的 assistant |

**一句话**：`tool_call_id` 是收银台的单号。没有单号，收银台不知道你在付哪一笔。

---

## 6. `arguments` 为什么是字符串

因为它是**传输格式**：模型吐出来的是文本，不是对象。服务端不能替你 `json.loads`，
因为它不知道你的 schema 里 `expression` 是字符串还是数组——只能原样给你，让你自己解析。

这带来两个必做的动作：

```python
args = json.loads(tc.function.arguments or "{}")   # ① 解析
# ② 校验：官方文档明确警告（见下）
```

> **官方原话**（Chat Completions API · `tool_calls.function.arguments`）：
> "Note that the model does not always generate valid JSON, and may hallucinate parameters
> not defined by your function schema. Validate the arguments in your code before calling your function."
>
> 模型并不总是生成有效的 JSON，并且可能会臆造出你函数模式中未定义的参数。在调用函数之前，请在代码中验证这些参数。

所以 `agent_loop.py` 里做了两层：
- `parse_arguments()`：解析失败 → 把错误回填，让模型重生成
- `ALLOWED_ARGS`：schema 里没声明的字段直接丢掉（`execute_tool` 里的 `dropped`）

---

## 7. 模型"怎么决定"调工具：它没有决策，只有采样

这一点想通了，工具调用的所有玄学都消失了。

模型不是在"判断该不该调工具"，它是在**逐个 token 预测**。
`tools` 参数做的事，是把「工具名 + 参数 schema」注入到上下文里，
于是"输出一个 tool_call"变成了**概率最高的下一个 token 序列**。

推论（都能用实验验证）：

1. **description 就是 prompt**。写得模糊，它就是随机挑一个。
   实测：加一个 `{"name":"get_info","description":"获取信息。"}`，问
   「帮我查一下 LangGraph 是什么」→ 它选了 `get_info` 而不是 `search_handbook`。
   把 description 改成「在本地手册里检索原文；不用于联网」→ 立刻选对。
   **同一模型、同一问句，只改 20 个字。**

2. **工具越多越容易选错**。不是模型笨，是候选集变大了。
   对策：拆工具、用 `enum` 收窄参数空间、在 description 里写"不用于 X"。

3. **它可能选对工具、填错参数**。所以参数校验是必需的，不是防御性编程。

---

## 8. 并行：一轮里的多个 `tool_calls`

最容易混的一对概念：

| 现象 | 几轮 | 几次请求 |
|---|---|---|
| 1 个工具 | 2 | 2 |
| **一轮里 3 个并行工具** | **2** | **2**（不是 4） |
| 串行两次搜索（搜完再搜） | 3 | 3 |
| 不需要工具 | 1 | 1 |

「多个工具」和「多轮」是正交的：并行是把同一轮的工作量摊开，轮数不变。

实现要点（`agent_loop.py:317` `run_batch`）：

```python
pool = ThreadPoolExecutor(max_workers=min(4, len(tool_calls)))
futures = [pool.submit(run_one, tc) for tc in tool_calls]
done, not_done = wait(futures, timeout=8)   # 整批共用一个 deadline
# 按 tool_calls 原顺序取结果，不按完成顺序
pool.shutdown(wait=False, cancel_futures=True)
```

三个坑：

1. **不能用 `with ThreadPoolExecutor(...)`**：它的 `__exit__` 会 `shutdown(wait=True)`，
   等于等所有线程跑完，超时白设。
2. **顺序要按提交顺序**，否则同一句话跑两次 messages 对不上，没法排查。
3. **"特殊情况快路径"会绕过保护**。我第一版写了 `if len(tool_calls)==1: return run_one(tc)`，
   结果单个工具绕过了线程池，也就绕过了 8 秒上限，卡死的接口拖了 9 秒。
   → **优化路径和异常路径不能走两条路。**

---

## 9. 流式下的 `tool_calls` 是**分片**到达的

这是接工具时最容易卡死的地方（`server.py:252` `stream_turn`）。

非流式一次给全；流式给你几十个 delta：

```
delta.tool_calls[0] = {index: 0, id: "call_x", function: {name: "web_search", arguments: ""}}
delta.tool_calls[0] = {index: 0, function: {arguments: "{\"que"}}
delta.tool_calls[0] = {index: 0, function: {arguments: "ry\":\"De"}}
...
```

必须**按 `index` 建槽位，把 `arguments` 字符串逐片拼接**：

```python
slot = slots.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
if tc.id:
    slot["id"] = tc.id                    # 用 = ：只出现一次
if tc.function and tc.function.name:
    slot["name"] = tc.function.name       # 用 = ：只出现一次
if tc.function and tc.function.arguments:
    slot["arguments"] += tc.function.arguments   # 用 += ：会重复出现
```

**为什么 id/name 用 `=` 而 arguments 用 `+=`**：前者只在第一片出现一次，后者被切成很多段。
搞反了，要么 `name` 被覆盖成空，要么 `arguments` 得到半截 JSON。

---

## 10. 失败不是异常，是一种结果

```python
except TypeError as e:
    return {"error": f"参数不匹配：{e}", "hint": f"{name} 的参数名是 {sorted(allowed)}"}
except Exception as e:
    return {"error": f"{type(e).__name__}: {e}", "hint": "换参数或换工具再试"}
```

为什么不能 `raise`：

- `raise` → 循环中断 → 用户看到 500，一无所获
- 回填 → 模型有机会换参数重试 / 换工具 / 老实说拿不到

实测（Day 12，超时用例）：

```
[观察] {"error": "TimeoutError: fetch_url 超过 8s 未返回，已放弃",
        "hint": "这个工具暂时不可用。换一个工具，或直接基于已有信息回答并说明没拿到。"}
答：抓取失败了……我重试一次也是同样的接口，没有别的工具能替代网页抓取，
    所以这次没能拿到该页面的正文。如果你手头有页面内容，可以直接贴给我。
```

**它没有编。** 这就是"回填 vs 抛出"的差别。

设计 `error` 的三要素：**什么失败了 + 为什么 + 你可以怎么办**。
不要回填 traceback——浪费 token，模型也看不懂。

---

## 11. 成本：每一轮都在为历史付钱

上下文每轮**全量重发**，所以 n 轮对话的总输入是 O(n²)（`long_chat.py` 实验 1）：

```
12 轮的内容本身 499 token，但每轮重发 → 总输入 3248 token（6.5 倍）
```

三条对策，按性价比排序：

| 手段 | 效果 | 代价 |
|---|---|---|
| **前缀缓存** | 命中部分便宜 **26 倍**（实测 $0.002095 → $0.000082） | 无，只要把不变的内容放前面 |
| 滑窗裁剪 | 线性降 | 丢掉的信息**永久消失** |
| 摘要压缩 | 线性降 | 多一次模型调用，有损 |

缓存那条最反直觉也最划算：同样的 14K token，命中时 $0.000082，未命中时 $0.002095。
规则就一条——**前缀一模一样**。所以顺序应当是：

```
[system 固定] → [长文档] → [历史] → [本轮问题]
  命中            命中      部分命中     必然不命中
```

---

## 12. 它和 ReAct、MCP 是什么关系

- **Function Calling**：模型侧协议。告诉模型"有哪些工具可以申请"。
- **ReAct**（W5）：一种**提示词范式**，把"想 → 做 → 看"写成明文，让模型自己循环。
  你 W2 手写的这个 while 循环，就是 ReAct 的骨架——ReAct 只是把"思考"显式写出来了。
- **MCP**（W7）：工具侧协议。把工具从"你的进程里的一个函数"变成"任何宿主都能调的服务"。
  你 `TOOLS` 里那段 JSON Schema，在 MCP 里叫 `inputSchema`，一字不差。

三者不替代，是叠在一起用的。

---

## 13. 五个常见误解

| 误解 | 实际 |
|---|---|
| 模型会执行函数 | 它只输出 JSON。执行永远是你的代码 |
| 一轮就能拿到结果 | 最少两轮：申请 → 执行 → 回执 → 再问 |
| `arguments` 是 dict | 是**字符串**，要 `json.loads`，而且可能是坏 JSON |
| `tool_calls` 为空是 None | 是空**列表**，判空写 `if not msg.tool_calls` |
| 多轮 = 多个工具 | 正交。一轮可以并行 3 个工具，轮数还是 2 |

---

## 14. 自测（分三层，答不出就回去看对应章节）

**能说（面试第一层）**
1. 一次工具调用要几次 HTTP 请求？为什么？
2. `tool_call_id` 干什么用？不填报什么？
3. 为什么 `arguments` 是字符串？
4. 一轮返回 3 个 `tool_calls`，要 append 几条消息？分别什么角色？
5. `required` 是提示还是约束？

**能写（第二层）**
6. 不看代码，写出 `run_agent` 那 12 行。
7. 把串行 for 改成并发，注意哪三件事？
8. 流式下怎么把 `arguments` 拼完整？为什么 `id` 用 `=` 而 `arguments` 用 `+=`？
9. 工具超时了，你返回什么？为什么不 `raise`？

**能改（第三层）**
10. 模型总选错工具，你有哪三种手段？
11. 工具返回 5KB 的 JSON，你怎么处理才不炸上下文？
12. 连续 3 轮调同一个工具同一个参数，怎么检测、怎么退出？
13. 把 `agent_loop.py` 的 3 个工具换成"只有 1 个工具但参数极其复杂"，会有什么新问题？
14. 如果模型返回的 `name` 不在 `REGISTRY` 里，你的代码会怎样？

---

## 附：代码地图

| 文件 | 对应哪天的知识点 |
|---|---|
| `agent_loop.py:394` | 主循环（申请/执行/回填/再问） |
| `agent_loop.py:317` | 并发执行 + 批次超时 |
| `agent_loop.py:274` | 异常兜底 + 参数白名单 |
| `server.py:252` | 流式分片归并 |
| `server.py:319` | `/chat/agent` 完整链路 |
| `tools_real.py` | 三个真工具（搜索/计算/SQL） |
| `context.py:109` | 滑窗裁剪（切点必须在 user 之前） |
| `context.py:153` | 摘要压缩 |
| `long_chat.py` | 六个成本实验 |
