# W3 · Day 18 速记：Embedding 选型与批量向量化

> 任务：embedding 选型（bge-m3 / text-embedding-3）；批量向量化；搞清维度、归一化、成本
> 产出：向量化脚本
> 交付：`encoder.py`（统一接口）+ `embed_build.py`（批量建索引）+ `s03_rag.embed` 接上开关

---

## 一、为什么必须换掉哈希向量

哈希向量（字符二元组 + crc32 打桶）只有一个作用：**验证链路通不通**。
它不理解语义，实测：

| 配对 | hash-512 | bge-small-zh-v1.5 |
|---|---|---|
| 滑窗裁剪 vs 滑窗裁剪 | 1.000 | 1.000 |
| **滑窗裁剪 vs 摘要压缩** | **0.000** | **0.366** |
| 学分 vs 总学分 | 0.707 | 0.828 |
| **RAG vs 检索增强生成** | **0.000** | **0.399** |

**这两行 0.000 → 0.366 / 0.399 就是"换 embedding 的收益"**，可以量化、可以写进简历。

---

## 二、选型表

| 模型 | 维度 | 上下文 | 体积 | 价格 | 适合 |
|---|---|---|---|---|---|
| **BAAI/bge-small-zh-v1.5** | **512** | 512 tok | **95 MB** | **0（本地）** | **本项目起点**：中文、块 400 字够用、CPU 秒级 |
| BAAI/bge-m3 | 1024 | 8192 tok | 2.2 GB | 0（本地） | 多语言、长文档、要精度时升级 |
| text-embedding-3-small | 1536 | 8191 tok | — | $0.02 / 1M | 有 OpenAI key，懒得本地部署 |
| text-embedding-3-large | 3072 | 8191 tok | — | $0.13 / 1M | 精度优先、预算充足 |
| 阿里 text-embedding-v3 | 1024 | 8192 tok | — | ≈¥0.0005/千（≈$0.07/1M） | 国内直连、OpenAI 兼容 |
| 智谱 embedding-3 | 2048 | 8192 tok | — | ≈同上 | 国内备选 |

**为什么先选 bge-small-zh 而不是 bge-m3：**
块只有 400 字（约 280 token），512 维完全够用；95MB 秒下、CPU 39 块/秒。
bge-m3 是 1024 维 2.2GB，只有在"长文档 + 多语言 + 精度瓶颈"时才值得换。

---

## 三、三个必须搞清楚的概念

### ① 维度

不是越大越好。维度决定**存储和计算**：

```
174 块 × 512 维 × 4 字节 =    356 KB
174 块 × 1536 维 × 4 字节 = 1,069 KB      ← 3 倍存储
```

100 万块时就是 2GB vs 6GB。而且维度高不代表准 —— 关键看**预训练语料是否匹配你的领域/语种**。

### ② 归一化

`encoder.py` 里三种实现**统一做归一化**，实测模长范围是精确的 `[1.0000, 1.0000]`。

为什么必须做：

- 不同模型的原始输出模长不同（有的 1.0，有的 12.3）
- 检索用的是余弦，不归一化就得每对都算 `dot/(|a||b|)`
- 归一化后 **余弦 = 点积**，一次乘法代替一次除法+两次开方
- 更重要的：**不归一化会按长度放大分数**，长块会挤进 top-k（Day 17 的破坏性实验验证过）

### ③ 成本

本项目语料 **78,260 字 ≈ 54,782 token**：

| 方案 | 建一次索引的成本 |
|---|---|
| bge-small-zh / bge-m3（本地） | **0 元** |
| text-embedding-3-small | ≈ $0.0011（**不到 1 分钱**） |
| text-embedding-3-large | ≈ $0.0071 |
| 阿里 text-embedding-v3 | ≈ $0.0038 |

**注意真正的成本不在"建一次"，在于"每次改分块都要重建"**。
所以要有两样东西：**缓存**（跳过已建好的）和**增量更新**（只编码新增的块）。

实测本地性能：**174 块 / 4.46 秒 = 39 块/秒**（CPU）。

---

## 四、实测：换 embedding 后 recall 变化

同一套语料、同一个 8 题评测集、同一个 `check_questions.py --compare`：

| 配置 | 哈希 | 真 embedding | 变化 |
|---|---|---|---|
| fixed + vector | 38% | **62%** | **+24** |
| fixed + bm25 | 62% | 62% | 0（对照） |
| fixed + hybrid | 62% | 69% | +7 |
| heading + vector | 56% | **81%** | **+25** |
| heading + bm25 | 81% | 81% | 0（对照） |
| heading + hybrid | 75% | 81% | +6 |

### 两个关键结论

**① BM25 那一列前后完全一样（81% / 62%）。**

这是最有说服力的对照：BM25 不用 embedding，所以只要能变好的只有"向量"那一路。
如果整张表都在动，说明是随机波动；**只有向量列动，说明变化真来自 embedding**。

**② 混合检索不再拖后腿了。**

Day 17 的疑问是「为什么 hybrid（75%）比纯 BM25（81%）还差」。
现在答案清楚了：**因为那一路是假向量，RRF 把噪声也抬进了 top-3。**

换成真 embedding 后，heading 下 vector = bm25 = hybrid = 81%，三者持平；
再往上的空间要靠 rerank（W4）。

---

## 五、实测：父子块终于赢了（Day 17 的悬案）

| 策略 | 哈希 recall | 真 embedding recall | 返回平均字数 |
|---|---|---|---|
| structured | 81% | 81% | 1241 |
| recursive | 75% | **81%** | 1990 |
| **parent_child** | 81% | **100%（8/8）** | **4263** |

**Day 17 的假设被验证了**：

> 「父子块的收益要等真 embedding 才能体现」—— 因为子块只有 150 字，
> 哈希向量 token 太少、噪声占比高，小块的语义优势发挥不出来。

现在：**8 条全中**。代价是返回平均 **4263 字**（structured 的 3.4 倍）——
这就是"上下文更全"的真实成本，W4 要拿它做精度/成本的权衡表。

---

## 六、顺手修的一个性能 bug

`check_questions.py` 原来把 `VectorIndex(texts)` 写在**每道题的循环里**：

```python
def retrieve(texts, query, ...):
    vi = R.VectorIndex(texts)    # ← 每题重建一次！
```

- 哈希时代：重建很便宜，看不出来
- 真 embedding：8 题 × 6 配置 = **48 次重建**，直接卡到十几分钟

改成「一个配置建一次，所有问题复用」后，6 配置全跑完约 **40 秒**。

> **教训：索引要建一次、查多次。** 这是检索系统的第一条性能常识，
> 但在"假实现的舒适区"里永远暴露不出来。

---

## 七、环境坑（下次会再遇到）

| 现象 | 原因 | 解法 |
|---|---|---|
| `pip install` 卡 10 分钟无输出 | **清华镜像下大文件卡死**（小文件正常） | `--index-url https://pypi.org/simple` |
| `fastembed` 下载模型失败 | 国内直连 HuggingFace 不通 | `HF_ENDPOINT=https://hf-mirror.com` |
| 仓库里多出 91MB | 模型缓存在 cwd | 已加 `.gitignore`：`fastembed_cache/` |

---

## 八、怎么用

```powershell
cd D:\learning\starter
$env:HF_ENDPOINT = "https://hf-mirror.com"     # 只需第一次下载模型时

# 1. 编码器自检（维度 + 语义相似度）
.\.venv\Scripts\python.exe encoder.py

# 2. 批量建索引（默认哈希；加 EMBED_BACKEND 换真模型）
$env:EMBED_BACKEND = "fastembed"
.\.venv\Scripts\python.exe embed_build.py --force

# 3. 对比：换 embedding 前后的 recall
.\.venv\Scripts\python.exe check_questions.py --compare

# 4. 对比：三种分块策略（现在 parent_child 应该是 100%）
.\.venv\Scripts\python.exe chunker.py
```

`EMBED_BACKEND` 三个值：`hash`（默认，基线）/ `fastembed`（本地）/ `api`（OpenAI 兼容）。

---

## 验收清单

- [x] `encoder.py` 三种实现，统一归一化，模长实测 1.0000
- [x] 语义相似度提升有数字（0.000 → 0.366 / 0.399）
- [x] 批量向量化：174 块 4.46s，39 块/秒，落盘 `.npy` + `meta.json`
- [x] 成本算清楚（本地 0 元；API 建一次 < 1 分钱）
- [x] 换 embedding 前后 recall 对比表（向量列 +24/+25，BM25 列不变）
- [x] 父子块验证：81% → **100%**，代价 3.4 倍返回字数
- [x] 修掉"每题重建索引"的性能 bug（48 次重建 → 6 次）