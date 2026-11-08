# Agent 实习准备 · starter

用手写代码把「大模型应用」这一套拆开来看的练习项目。
不是教程仓库，是一个**边学边长的实验台** —— 每周往里加东西。

> 这个文件只讲**代码本身**：怎么跑、每个文件干什么、为什么这么选。
> 学习计划、时间安排、看什么课，都不在这里 —— 见文末「文档分工」。

---

## 一、怎么跑

### 环境

```bash
# Python 3.13（3.11+ 都行）
cd starter
python -m venv .venv
.venv\Scripts\activate          # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell 注意：运行 venv 里的 Python 必须写 `.\` 开头，
否则 PowerShell 会把 `.venv` 当成模块名，报「无法加载模块」。

### 配置

复制 `.env.example` 为 `.env`，填入 Key：

```ini
LLM_API_KEY=sk-你的key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
```

`.env` 已在 `.gitignore` 里，不会被提交。

### 常用命令

```bash
# 冒烟测试（4 次调用，约 ¥0.001，10 秒）—— 改完 common.py 先跑这个
.venv\Scripts\python.exe s01_client.py

# 流式与 SSE 原理
.venv\Scripts\python.exe stream_lab.py 1

# 结构化输出与校验重试
.venv\Scripts\python.exe json_lab.py 3

# 启动 HTTP 服务（改完代码自动重启）
.venv\Scripts\python.exe -m uvicorn server:app --reload --port 8000

# 停服务：在那个终端按 Ctrl+C（--reload 模式可能要按两次）
```

---

## 二、目录结构

### 基础层

| 文件 | 作用 |
|---|---|
| `common.py` | 最小可用的调用封装（**故意不加重试**，作为对照基线） |
| `llm_client.py` | 硬化版封装：超时 / 重试 / 结构化日志 |

### W1 · 环境与调用

| 文件 | 练什么 |
|---|---|
| `hello_llm.py` | 第一个 chat completion，15 行，逐行注释 |
| `s01_client.py` | 阶段一总复习：调用 / 流式 / 结构化 / 算钱 |
| `chat_loop.py` | 多轮对话 + 上下文滑窗裁剪 |
| `params_lab.py` | 参数实验台：system 权重、temperature、max_tokens、top_p |
| `build_client.py` | 封装是怎么一步步补出来的（v1→v7） |
| `stream_lab.py` | SSE 原理、chunk 结构、usage 统计、原始字节 |
| `json_lab.py` | JSON mode、Pydantic 校验、失败重试、schema 约束 |
| `server.py` + `static/index.html` | FastAPI 服务 + 网页聊天界面 |

### W2 起（待做）

| 文件 | 对应周 |
|---|---|
| `s02_tools.py` | W2 · 手写 function calling 循环 |
| `s03_rag.py` | W3–W4 · RAG 检索 |
| `s04_eval.py` | W4 · 评测与消融实验 |
| `s05_react.py` | W5 · 手写 ReAct |
| `s06_langgraph.py` | W6 · LangGraph 图编排 |
| `s07_mcp_server.py` | W7 · MCP server |

### 其他

```
data/handbook.md          示例语料（换成自己的资料）
eval/questions.jsonl      评测集模板
llm_calls.jsonl           结构化调用日志（每次调用一行 JSON）
notes/                    学习笔记
```

---

## 三、技术选型与为什么

> 这一节是给面试准备的：每个选择都要能说出「为什么是它，不是什么」。

**模型：DeepSeek `deepseek-flash`**
便宜（输出 $1.2/百万 token）、兼容 OpenAI 协议（换模型只改 `.env` 两行）、
支持 function calling 和 JSON mode。

**为什么关掉思考模式？**
V4 默认开启 thinking，会先输出 `reasoning_content` 再给答案。带来两个问题：
① `temperature` 被忽略；② 带 `tools` 时必须把上一轮 `reasoning_content` 原样回传，
否则 400。练习阶段要的是可预期行为，所以 `common.py` 里默认 `thinking: disabled`。

**为什么 `common.py` 故意不加重试？**
它是对照基线，`llm_client.py` 才是硬化版。**没有基线就看不出「加了重试」值多少钱** ——
和 RAG 里要保留「只用向量检索」那组配置是同一个道理。

**为什么用 `AsyncOpenAI` 而不是 `OpenAI`？**
同步 SDK 在 `async def` 里调用会阻塞事件循环，一个请求卡住整台服务器。
流式接口必须用异步客户端。

**为什么 SSE 而不是 WebSocket？**
聊天只需要服务端单向推送；SSE 基于普通 HTTP，穿代理/防火墙容易，
浏览器 `EventSource` 还能自动重连。WebSocket 是双向协议，这里属于过剩。

**为什么流式要加 `X-Accel-Buffering: no`？**
Nginx 默认会缓冲响应，把 SSE 攒成一坨再发。本地测试是流式的，一上服务器就变成整段蹦出。

**为什么多轮对话由前端传 `history`？**
服务端保持无状态：可随时重启、可水平扩容，上下文由客户端带着走。
代价是历史越长每轮 token 越多，后面要靠裁剪 / 摘要 / 检索式记忆解决。

**为什么前端用原生 JS，不引 React？**
200 行能做完的事，先知道框架在替你做什么，再决定要不要用。

---

## 四、踩过的坑

按时间顺序，每条都是真实踩到的。

| # | 现象 | 原因 | 结论 |
|---|---|---|---|
| 1 | `pip install` 卡住 | 默认走国外源 | 配清华镜像 `pip config set global.index-url` |
| 2 | `python` 找不到 | 装 Python 没勾 Add to PATH | 重装并勾选 |
| 3 | `ModuleNotFoundError` | 虚拟环境没激活 | 或用完整路径 `.venv\Scripts\python.exe` |
| 4 | pip 升级中断，目录里多出 `pip-*` 垃圾 | 升级过程被打断 | 加进 `.gitignore`；别再 `pip install --upgrade pip` |
| 5 | 带 tools 请求报 400 | V4 思考模式要求回传 `reasoning_content` | 关掉思考模式 |
| 6 | 设了 `top_p=0.1` 但输出依然发散 | `deepseek-flash` 非思考模式下 `top_p` 被忽略 | **参数不是永远有效的，要实测** |
| 7 | `json.loads` 对模型输出报错 | 输出裹了 ` ```json ` 围栏 | 写 `parse_json_loose()` |
| 8 | JSON mode 报 400 | prompt 里没有 "json" 这个词 | JSON mode 的硬性要求 |
| 9 | 强制枚举 + 重试，结果「杭州」变「上海」 | 模型被枚举逼着瞎选 | 关键字段留 `raw` 或放开类型 |
| 10 | 流式页面整段蹦出来 | 前端没加 `flush`，或链路被缓冲 | `print(..., flush=True)` / `X-Accel-Buffering` |
| 11 | PowerShell 跑 `.venv\...\python.exe` 报「无法加载模块」 | 相对路径要以 `.\` 开头 | 写 `.\.venv\Scripts\python.exe` |
| 12 | 浏览器「拒绝连接」 | 服务器进程没在跑 | 先看终端有没有 `Uvicorn running` |

### W1 收口补漏（11/08）

Day 7 把前几天的欠账统一补掉：

| 位置 | 原来 | 现在 |
|---|---|---|
| `s01_client.py::extract` | 正则裸剥围栏，失败直接抛 | 宽松 JSON 提取 + 校验失败回填重试（最多 2 次） |
| `s01_client.py::step4_cost` | 只打印 token，不算钱 | 读 `common.LAST_USAGE`，按单价算本次金额 |
| `json_lab.py::Candidate` | `city` 必填枚举，杭州被迫变上海 | 加 `city_raw` 存原值，`city` 允许留空 |
| `server.py::build_messages` | 接口忽略 `history`，多轮对话无效 | 抽出 `build_messages`，`/chat` 与 `/chat/stream` 共用 |

> 还没做（留到 W2）：`/chat/stream` 在上游异常时没有单独发 `error` 事件，
> 前端只能靠连接中断来判断。补法是在 `event_generator` 里包一层 `try/except`，
> 异常时 `yield data: {"error": "..."}`。

---

## 附：这个仓库以外的文档

代码之外的学习材料都在 `D:\learning\`，各管一块，**不重复**：

| 想知道 | 看哪个 |
|---|---|
| 今天该做什么、这周该做什么 | `Agent实习冲刺包_学习计划表.xlsx` |
| 某个任务缺哪块知识、补多久 | `Agent实习冲刺包_知识与资源.docx` |
| 该看哪门课、看哪几节 | `Agent实习冲刺包_视频跟练路径.docx` |
| 卡住了、不知道从哪下手 | `Agent实习冲刺包_动手手册.docx` |
| 面试题怎么答 | `Agent实习冲刺包_八股答案.docx` |
| 简历怎么写 | `Agent实习冲刺包_简历模板.docx` |
| 更长线的（20 周）路线 | `agent开发实习-20周学习规划.md` |
