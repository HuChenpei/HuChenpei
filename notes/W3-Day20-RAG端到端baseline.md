# W3 · Day 20 速记：RAG 端到端跑通 + baseline 数据

> 任务：基础 RAG 跑通（召回 top-k → 拼 prompt → 生成）；先把 baseline 记录成表格
> 产出：baseline 数据
> 交付：`rag_e2e.py` + `data/rag/baseline_*.md` / `.json`

---

## 一、链路长什么样

```
问题
 └→ 检索（hybrid：向量 + BM25 → RRF）→ top-k 块
      └→ 拼 context：「[1] (出处) 正文…」
           └→ system（只根据资料回答 + 必须标 [编号] + 不知道就说不知道）
                └→ user（资料 + 问题）
                     └→ deepseek-flash（temperature=0）
                          └→ 记录：答案 / 引用数 / 拒答 / token / 耗时 / 成本
```

三条写进 prompt 的硬约束（缺一条 RAG 就不可用）：

1. **只根据【资料】回答** —— 否则模型用自己的知识，你的检索白做
2. **每个结论标 [编号]** —— 没有引用就无法溯源，等于没有答案
3. **资料没有就说「根据现有资料无法回答」** —— 防幻觉的最后一道闸

---

## 二、baseline 必须记「配置指纹」

```json
{
  "prompt_version": "v1",
  "encoder": "fastembed",
  "chunker": "recursive",
  "retrieval_mode": "hybrid",
  "top_k": 3,
  "corpus_chunks": 174,
  "model": "deepseek-flash",
  "temperature": 0.0
}
```

> **不加这一节，三个月后你不知道那个分数是什么配置跑出来的，对比就失效了。**
> 这是 baseline 和"随手跑一下"的唯一区别。

---

## 三、baseline 对比表（真实结果）

同一套 8 道正例 + 2 道拒答题，deepseek-flash，temperature=0：

```
配置                         检索命中  答案覆盖  带引用  拒答   延迟     成本
──────────────────────────────────────────────────────────────────────────
recursive / bm25 / k=3       4/8     3/8     8/8   2/2   0.71s   $0.0228
recursive / hybrid / k=3     4/8     4/8     8/8   2/2   0.74s   $0.0214
structured / hybrid / k=3    5/8     4/8     8/8   2/2   0.76s   $0.0179
recursive / hybrid / k=5     4/8     4/8     8/8   2/2   0.80s   $0.0325
```

单题成本约 **$0.002**（约 1.4 分钱），一次全量跑 10 题约 **$0.02**。

---

## 四、三个发现（这才是 baseline 的价值）

### ① 答案覆盖率 ≈ 检索命中率，天花板由检索决定

recursive/hybrid：检索 4/8 → 答案 4/8，**逐题一一对应**。
bm25：检索 4/8 → 答案 3/8（更差，因为纯关键词召回的块不够用）。

> **顺序永远是：先看检索，再看答案。** 检索没覆盖的题，模型再强也答不对——
> 因为它被 system 约束成"只能用资料"。

### ② `structured` 检索 5/8 但答案只有 4/8 —— 结果发现是**我的指标有问题**

差的那 1 题是 q2（滑窗 vs 摘要），锚点是 `永久消失`。模型的回答是：

> 「滑窗裁剪会让模型真的忘掉前面聊过的事。资料中明确对比：滑窗后模型**真的忘了**（"第一个问题已经忘了"），而摘要后还记得，但记得的是"要点"不是原文 [1]。」

**内容完全正确**，只是没有逐字出现「永久消失」四个字。

**这是生成侧评测的经典陷阱**：字面锚点匹配会把正确答案判成错误。

> 结论：**检索侧可以用字面锚点（原文里必然有），生成侧不行**（模型会换说法）。
> 生成侧要换成语义匹配或人工判分 —— 这是 W4 评测体系要解决的第一件事。

### ③ k 从 3 提到 5：检索没变，成本 +52%

```
k=3 → 检索 4/8，成本 $0.0214
k=5 → 检索 4/8，成本 $0.0325   （+52%）
```

**加召回不解决问题**，说明瓶颈不在"召回太少"，而在**排序**（正确的块没进前 3）或**分块**（块里缺关键句）。

> 这也是一个反直觉的工程判断：**遇到"检索不到"，第一反应不应该是加大 k。**
> 先看那 8 题里失败的是哪几题、锚点落在哪个块、那块排第几 —— 定位比加大参数有用。

---

## 五、拒答与引用：两个已经达标的能力

- **拒答 2/2**：问「图书馆几点闭馆」「2027 AI 薪资」都正确回答「根据现有资料无法回答」
- **引用 8/8**：每条回答都带了 [编号]

这两项说明 prompt v1 的**约束式指令是有效的**——措辞够硬，模型就守规矩。

---

## 六、踩到的两个代码坑

### ① `from common import LAST_USAGE` 拿的是快照

```python
# ❌ 永远拿到 None
from common import LAST_USAGE
chat(...)          # 内部 global LAST_USAGE = resp.usage
LAST_USAGE         # 还是 None（导入时的值被复制了）

# ✅ 通过模块属性访问
import common
chat(...)
common.LAST_USAGE  # 拿到最新的
```

### ② `LAST_USAGE` 原来没在模块级声明

`common.py` 里只有 `chat()` 内部的 `global LAST_USAGE`，所以**第一次调用之前**导入会 `ImportError`。
已补：`LAST_USAGE = None` 放在模块级。

> 这类"global 只在函数里创建"的写法，坑不在运行期，在**导入期**。

---

## 七、怎么用

```powershell
cd D:\learning\starter
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:EMBED_BACKEND = "fastembed"

# 跑 baseline（默认 recursive/hybrid/k3）
.\.venv\Scripts\python.exe rag_e2e.py

# 换配置跑
.\.venv\Scripts\python.exe rag_e2e.py --chunker structured
.\.venv\Scripts\python.exe rag_e2e.py --mode bm25
.\.venv\Scripts\python.exe rag_e2e.py --k 5

# 看所有配置的对比表
.\.venv\Scripts\python.exe rag_e2e.py --summary
```

输出：

```
data/rag/baseline_k3-recursive-hybrid-fastembed.md    ← 人看的表
data/rag/baseline_k3-recursive-hybrid-fastembed.json  ← 机器比对的原始记录（含答案全文）
```

---

## 八、下一步（W4 的入口）

1. **升级评测指标**：生成侧从"字面锚点"改成"语义匹配"（用 embedding 比相似度）或引入人工判分
2. **定位失败题**：8 题里失败 4 题，逐题查"锚点在哪个块、排第几"，找出是分块问题还是排序问题
3. **上真 rerank**：现在 rerank 还是词面重合度占位
4. **评测集扩到 50 条**：8 条太少，4/8 和 5/8 的差异可能只是噪声

---

## 验收清单

- [x] 端到端跑通：召回 → prompt → 生成 → 指标
- [x] prompt v1 三条硬约束（只依据资料 / 标编号 / 拒答）
- [x] 配置指纹写入 baseline（8 个字段）
- [x] 4 组配置对比表（chunker × mode × k）
- [x] 指标四组：检索命中 / 答案覆盖 / 引用数 / 拒答
- [x] 成本与延迟记录（单题 $0.002，平均 0.74s）
- [x] 拒答测试 2/2、引用 8/8
- [x] 发现并记录"字面锚点会误判正确答案"
- [x] 修掉 `LAST_USAGE` 的两个坑（模块级声明 + 快照导入）