# starter 练习 —— 按顺序手敲的 7 个骨架

这不是一个能直接跑的项目，是**7 个递进的练习文件**。每个文件都带着 `TODO`，
你的任务是把它填完、跑通、看到输出，而不是读懂它。

## 顺序（别跳）

| 文件 | 对应计划表 | 你要产出的能力 |
|---|---|---|
| `s01_client.py` | W1 | 会调 API、会流式、会算钱 |
| `s02_tools.py` | W2 | **不用框架**手写 function calling 循环 |
| `s03_rag.py` | W3–W4 | 分块 + 混合检索 + RRF，能跑出答案 |
| `s04_eval.py` | W4 | 会做评测，能说出「提升了多少」 |
| `s05_react.py` | W5 | 手写 ReAct，看得见 thought/action/observation |
| `s06_langgraph.py` | W6 | 用图编排重写同一个 Agent |
| `s07_mcp_server.py` | W7 | 写一个能被别的应用调用的 MCP server |

## 怎么跑

```bash
cd starter
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
# 然后编辑 .env，填入你的 API Key
```

> 用什么模型都行。DeepSeek、通义、智谱、Kimi 都兼容 OpenAI 协议，
> 改 `.env` 里的 `LLM_BASE_URL` 和 `LLM_MODEL` 即可。
> 注意：部分厂商的 `base_url` 结尾要带 `/v1`，部分不要，报 404 就先查这个。

## 每个文件的验收标准

不是「跑通了」，而是你能回答这三个问题：

1. **输入是什么、输出是什么** —— 能画出数据在函数之间怎么流动
2. **如果我把这一行删掉会怎样** —— 能说出它为什么必须存在
3. **它慢在哪、贵在哪** —— 能指出瓶颈和 token 花在哪一步

`TODO` 分两种标记：

- `TODO(必须)` —— 不做完后面跑不动
- `TODO(加餐)` —— 做完有余力再补，面试加分项

## 常见报错对照

| 报错 | 原因 | 怎么办 |
|---|---|---|
| `AuthenticationError` | Key 错 / 没读到 .env | 确认 `.env` 和脚本**在同一层目录**，`print(os.getenv("LLM_API_KEY"))` 看是不是 None |
| `404 Not Found` | base_url 不对 | 试 `https://api.deepseek.com` 和 `https://api.deepseek.com/v1` 两种 |
| `ModuleNotFoundError` | 没激活虚拟环境 | 看命令行前面有没有 `(.venv)` |
| 模型不返回 tool_calls | 模型不支持 / tools 没传 | 换支持 function calling 的模型；确认 `tools=TOOLS` 真的传进去了 |
| 中文乱码 | Windows 控制台编码 | `chcp 65001`，或 `set PYTHONIOENCODING=utf-8` |

## 一条纪律

**不要复制粘贴。** 手敲。敲错、报错、修好——这个过程本身就是面试能讲的东西。
复制粘贴跑通的项目，面试官问第二句你就露馅了。
