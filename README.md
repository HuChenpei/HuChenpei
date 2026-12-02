# 你好，我是胡琛培 👋

华南师范大学 · 软件工程 · 本科大三（2028 届）　｜　方向：**AI 应用开发（AI Agent / RAG）**

- 🔍 正在找 **2026 寒假 AI 应用开发 / 大模型应用实习**（广州 / 深圳；寒假全职，开学后每周可到岗 3 天）
- 🛠 关注的事：把大模型接进真实的数据和真实的工具 —— 检索要能量化召回，工具要能兜住失败，长对话要能控住成本
- 📫 1447976610@qq.com

---

## 我的项目

| 仓库 | 一句话 | 技术点 |
|---|---|---|
| [**docx-rag-filler**](https://github.com/HuChenpei/docx-rag-filler) | 给带 `{{占位符}}` 的 Word 模板自动填充内容，保留原格式，未命中字段标「待补充」而非编造 | LangGraph 编排 · 本地 RAG · 内存向量库 · 格式保留回填 |
| [**agent-learning**](https://github.com/HuChenpei/HuChenpei) | 本页这个仓库：从零手写 LLM 应用全链路，每层都自己实现再用量化评测验证 | Function Calling · RAG 全链路 · 分块四策略 · embedding 升级 · recall@k 评测 |

---

## 关于这个仓库

从零手写 **LLM 应用全链路**：Function Calling、RAG 检索与评测、向量库接入、上下文管理与服务化。
不是教程复刻，是一个**边学边长的实验台**——每一层都自己实现一遍，再用评测数据验证改动。

> 核心原则：**不依赖框架**。LangChain / LlamaIndex 里做的事，这里都手写一遍，
> 这样才知道每个抽象在替你解决什么问题、以及它解决不了什么。

---

## 一、这个仓库证明了什么

| 能力 | 实测结果 | 位置 |
|---|---|---|
| RAG 全链路（解析 → 分块 → 向量化 → 混合检索 → 融合 → 重排） | 标注集 **recall@3 81% → 100%**（8/8） | `s03_rag.py` / `chunker.py` |
| PDF 解析的字符级坑 | 定位并修复 **康熙部首字形 72 处**（修复前关键词检索全失配） | `docparse.py` |
| 分块策略对比 | 四类分块（定长 / 递归 / 结构 / 父子块），句子完整率 **21% → 64%** | `chunker.py` |
| embedding 升级 | all-MiniLM（英文）→ **bge-small-zh**，recall@3 **29% → 71%** | `encoder.py` |
| 向量库接入 | Chroma 建库 + CRUD + 元数据过滤；与暴力检索对比（一致性 8/8） | `vector_store.py` |
| Function Calling | 手写 `tool_calls` 循环：并发、8s 批次超时、失败回填自愈、防死循环 | `agent_loop.py` |
| 上下文管理 | 前缀缓存使同量 token 成本降约 **26 倍**；滑窗 / 摘要两级裁剪 | `context.py` / `long_chat.py` |
| 端到端评测 | 4 组配置 baseline（检索命中 / 答案覆盖 / 引用 / 拒答 / 成本） | `rag_e2e.py` |

> 所有数字都来自仓库里的脚本，可直接复跑：`check_questions.py --compare`、`chunker.py`、`rag_e2e.py --summary`。

---

## 二、目录结构

```
├── 基础链路
│   ├── common.py            最小 chat 封装（OpenAI 兼容 API + usage 统计）
│   ├── chat_loop.py         多轮对话
│   ├── s02_tools.py         工具 schema 与调用骨架（含 TODO 版，保留作对照）
│   ├── agent_loop.py        手写 Agent 循环：并行工具、批次超时、防死循环
│   └── tools_real.py        三个真实工具：联网搜索 / AST 安全求值 / SQLite 只读
│
├── Prompt 工程
│   └── prompts/             三套模板（抽取 / 分类 / 生成）+ 校验失败回填重试
│
├── 上下文
│   ├── context.py           token 估算、配对校验、滑窗 / 摘要裁剪、成本换算
│   └── long_chat.py         6 个实验：校准、O(n²)、裁剪策略、缓存收益
│
├── RAG
│   ├── docparse.py          md / docx / pdf 解析清洗（康熙部首归一、表格管道化）
│   ├── s03_rag.py           手写检索：向量 + BM25 + RRF + 重排 + Pipeline
│   ├── chunker.py           四类分块策略 + 四指标对比
│   ├── encoder.py           embedding 接口层（hash / fastembed / API 三种后端）
│   ├── embed_build.py       批量向量化 + 落盘 + 成本报告
│   ├── vector_store.py      Chroma 接入：建库 / CRUD / 元数据过滤
│   ├── check_questions.py   recall@k 评测（六配置对比）
│   ├── rag_e2e.py           端到端 baseline（检索 + 生成 + 拒答 + 成本）
│   ├── rag_walkthrough.py   六环节逐步演示（不调模型，只打印中间数据）
│   └── rag_min_practice.py  检索手写练习：五步骨架 + 自动对照参考实现
│
├── 其他
│   ├── server.py            FastAPI + SSE 流式服务
│   ├── desensitize.py       可逆脱敏：占位符替换 + 本地映射表还原
│   └── notes/               每天的知识笔记与踩坑记录
```

---

## 三、快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env      # 填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
```

> Windows PowerShell 里运行 venv 内的 Python 必须写 `.\` 开头，
> 否则会被当成模块名，报「无法加载模块」。

### 最值得先跑的三个

```powershell
# 1. 六环节逐步演示：看每一步的数据长什么样（不花钱）
.\.venv\Scripts\python.exe rag_walkthrough.py

# 2. 检索评测：六种配置的 recall@k 对比
.\.venv\Scripts\python.exe check_questions.py --compare

# 3. 分块策略对比：块数 / recall / 句子完整率 / 碎片率
.\.venv\Scripts\python.exe chunker.py
```

换真 embedding 再跑一遍（对比收益）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:EMBED_BACKEND = "fastembed"
.\.venv\Scripts\python.exe check_questions.py --compare
```

---

## 四、几个关键判断（面试常问）

**① 为什么手写而不上框架？**
框架把「检索」包成一个函数，你就看不到向量与 BM25 的量纲差异、看不到 RRF 为什么要丢掉分数。
这个仓库里 `VectorIndex.search`（5 行）、`BM25.search`（17 行）、`rrf`（8 行）就是检索的全部。

**② 为什么哈希向量只能当基线？**
字符二元组 + crc32 打桶，本质是「字面重合度」。实测 `cos('滑窗裁剪','摘要压缩') = 0.000`，
而真模型是 0.366。它唯一的价值是验证链路通不通。

**③ 为什么混合检索有时比单 BM25 还差？**
假 embedding 时 hybrid 75% < BM25 81%——因为 RRF 会把噪声也抬进 top-3。
换成真模型后两者持平。**融合的前提是每一路都靠谱。**

**④ 分块和 embedding 哪个影响更大？**
两个都影响，而且耦合：父子块在假向量下 81%（无优势），换真向量后 **100%**。
效果 = 分块粒度 × 向量语义质量，缺一个都上不去。

**⑤ 评测指标本身会骗人。**
检索侧可以用字面锚点（原文必然出现），生成侧不行——模型会换说法。
实测有一次把「内容完全正确」的回答判成错误，只因锚点要求 `永久消失` 四个字。

---

## 五、已知局限

- 评测集只有 8 条（RAG）/ 7 条（embedding），统计意义有限，差距可能含噪声
- 重排用的是词面重合度占位实现，**还没接 cross-encoder**
- 向量检索是暴力循环（flat），258 块够用，没做 ANN
- 增量索引未实现：改一篇文档要全量重编码
- `notes/` 是学习笔记，不是规范文档，部分结论带时间戳（当时成立，后续实验可能已推翻）

---

## 六、学习路径

按天推进，每天一个可验收的产物，笔记在 [`notes/`](notes/)：

```
Day 8  function calling 原理        → 两轮 HTTP、tool_calls 配对
Day 9  手写 Agent 循环              → agent_loop.py
Day 10 多工具并发与超时             → 8s 批次超时、失败回填
Day 11 Prompt 工程                  → prompts/ 三模板 + 校验重试
Day 12 真实工具接入                 → web_search / calculate / SQLite
Day 13 上下文裁剪与成本             → 滑窗 / 摘要 / 前缀缓存 26 倍
Day 16 文档解析清洗                 → 康熙部首 72 处、22 张表格
Day 17 分块策略                     → 四类对比 + 句子完整率
Day 18 向量化与选型                 → bge-small-zh、批量、成本
Day 19 向量库接入                   → Chroma CRUD + 元数据过滤
Day 20 端到端 baseline              → 四组配置 + 拒答测试
```

---

## 七、License

MIT