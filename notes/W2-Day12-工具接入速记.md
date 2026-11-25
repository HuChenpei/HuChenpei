# W2 · Day 12 速记：把真工具接进 chatbot

> 任务：把 3 个真实工具接进 chatbot（网页搜索 / 计算器 / SQLite 查询）
> 产出：能真正干活的 bot
> 交付：`tools_real.py` + `make_demo_db.py` + `server.py:/chat/agent` + `static/index.html`

---

## 1. 「真工具」比「桩工具」多出来的东西

`s02` 里的 `search_web` 是假数据，只需要一个 `return`。真工具多出这四件事：

| 多出来的 | 具体表现 | 不处理会怎样 |
|---|---|---|
| 鉴权 | `Authorization: Bearer <key>` | 401 |
| 网络失败 | 超时、DNS、5xx | 循环卡死或抛异常 |
| 计费 | Search API 按**次**计费（$0.75/1000 次），不是按 token | 一次对话搜 5 次 = 5 次费用 |
| 数据结构不稳定 | 字段可能缺失、返回空数组 | `KeyError` |

所以真工具的代码里，`try/except` 不是"防御性编程"，是**主流程**。

## 2. 同步工具放进 async 服务：三条线

FastAPI 的 `async def` 里不能直接跑阻塞代码，否则一个搜索把整个事件循环卡住，
所有用户排队。三条线缺一不可：

```python
result = await asyncio.wait_for(                    # ③ 超时
    asyncio.to_thread(execute_tool, name, args),    # ② 丢线程
    timeout=25,
)
...
done = await asyncio.gather(*(run_one_call(c) for c in calls))   # ① 并发
```

- `asyncio.to_thread` ≈ Day 10 的 `ThreadPoolExecutor`，只是异步版的写法
- `asyncio.gather` ≈ 同时 wait 所有 future
- `wait_for` ≈ 整批的 deadline。注意它只是"我不等了"，线程还在跑（和 Day 10 一样）

## 3. 流式下 `tool_calls` 是**分片**到达的

这是接工具时最容易卡住的地方。非流式一次性给你：

```json
{"tool_calls": [{"id": "call_x", "function": {"name": "web_search", "arguments": "{\"query\":\"…\"}"}}]}
```

流式下它被切成几十个 delta，每片只带一部分：

```
delta.tool_calls[0] = {index: 0, id: "call_x", function: {name: "web_search", arguments: ""}}
delta.tool_calls[0] = {index: 0, function: {arguments: "{\"que"}}
delta.tool_calls[0] = {index: 0, function: {arguments: "ry\":\"De"}}
...
```

**必须按 `index` 建槽位，把 `arguments` 字符串逐片拼起来**，否则拿到半截 JSON，
`json.loads` 必炸。`id` 和 `name` 也只在第一片出现一次，别指望每片都有。

## 4. SQL 工具的三道防线

```
① 语法白名单：只允许 SELECT / WITH 开头，且不含 insert/update/delete/drop…
② 只读连接：sqlite3.connect("file:...?mode=ro", uri=True)
③ 自动 LIMIT：没写 limit 就补上，防止 SELECT * 把几万行灌进上下文
```

第②条是关键：**即使第①条被绕过，数据库层面也写不进去**。这叫纵深防御——
安全措施不能只有一层。

真实的 Text-to-SQL 系统还要加：行级权限（用户只能查自己的数据）、查询超时、资源配额。

## 5. 为什么搜索返回 `summary` 而不是 `content`

DeepSeek Search API 两个字段：

- `summary`：600–800 字，**给模型读的**
- `content`：整页正文，几万 token

塞 `content` 进去，一次搜索就能把上下文预算烧光。**工具返回什么，要为"下一轮请求"着想**。

## 6. 前端为什么要显示工具轨迹

不显示的话，用户看到的是「卡了 2 秒，突然出现答案」。
显示了之后变成「→ web_search {"query":"…"} ← 366ms」——**等待从"不可解释"变成"可解释"**。

这是 Agent 产品和普通聊天产品体验上最大的差别之一。

---

## 验收清单

- [x] `web_search` 能搜到真实结果（DeepSeek Search API）
- [x] `calculate` 能算，且拒绝 `eval`
- [x] `query_sqlite` 能查 JOIN/聚合，且拒绝 `DELETE`
- [x] 一句话里两个需求 → 两个工具**并发**执行
- [x] 工具失败 → error 回填 → 模型自己改口，不崩
- [x] 前端的「用工具」开关关掉后，还是原来那个纯聊天
- [x] 一条消息里能看到 `→ 工具名` 和 `← 结果 · 耗时`
