# W3 · Day 19 速记：向量库接入（Chroma）与 Milvus 对比

> 任务：Chroma 上手，增删改查、元数据过滤；对比 Milvus 的差异
> 产出：向量库接入
> 交付：`vector_store.py`（建库 + 对比 + CRUD 演示）

---

## 一、先回答一个问题：为什么要向量库

你现在的检索是**暴力比对**（flat index）：

```python
scored = [(cosine(qv, v), i) for i, v in enumerate(self.vecs)]   # 全量算一遍
```

| 数据量 | 一次查询的计算量 | 体验 |
|---|---|---|
| 174 块 | 174 次点积 | **23 ms**，完全够用 |
| 100 万块 | 100 万次点积 | 秒级，不可接受 |

向量库干的事：建 **HNSW 图**（近邻图），查询时跳着找，O(n) → O(log n)，代价是**可能漏掉真正的最近邻**（近似检索）。

> **关键认知：向量库不改变"相似度怎么算"，它改变"怎么快速找到"。**

---

## 二、Chroma 的三层用法

```python
EphemeralClient()                     # 纯内存，进程结束就没了 → 单测
PersistentClient(path="...")          # 落盘到目录 → 本地开发
HttpClient(host="localhost", port=8000)  # 连独立服务 → 生产（Milvus/Qdrant 同角色）
```

### 核心 API 就这五个

```python
col = client.get_or_create_collection("corpus", metadata={"hnsw:space": "cosine"})

col.upsert(ids=[...], embeddings=[...], documents=[...], metadatas=[...])   # 增/改
col.query(query_embeddings=[qv], n_results=3, where={"doc": "笔记A"})        # 查
col.update(ids=[...], metadatas=[...])                                     # 改元数据
col.delete(ids=[...])  /  col.delete(where={...})                          # 删
col.count()                                                                # 数
```

---

## 三、三个必须注意的坑

### 坑 ① 一定要传自己算的 embeddings

不传的话，Chroma 会用它内置的 `all-MiniLM-L6-v2`——**英文小模型**，中文效果差，而且和外部算的向量**不是同一套坐标系**。

```python
col = client.get_or_create_collection(name=..., embedding_function=None)  # 关掉内置
col.upsert(ids=..., embeddings=enc.encode(texts), ...)                    # 自己传
```

### 坑 ② 距离度量必须显式设成 cosine

默认是 **l2（平方欧氏距离）**，返回的 `distance` 和余弦相似度没有换算关系。
设成 cosine 之后才有 `相似度 = 1 - distance` 这个关系。

### 坑 ③ id 必须稳定

```python
# ❌ 用 uuid：每次重建 = 重复插入，库越堆越大
# ✅ 用「文档名 + 序号」或内容 hash：upsert 同 id 直接覆盖
ids = [f"{doc}#{i:04d}" for ...]
```

---

## 四、实测：Chroma vs 暴力检索

环境：174 块（recursive 策略）、bge-small-zh 512 维、8 条评测集

```
编码 4.14s · 写入 0.08s · 库内 174 条

延迟（8 条查询，含编码）
    暴力检索   23.1 ms
    Chroma    153.4 ms        ← 小规模下反而慢 6.6 倍

结果一致性（top3 文档级）   8/8 完全一致
recall@3                   暴力 75%  ·  Chroma 75%   ← 没有损失
```

### 两个反直觉的结论

**① 258 块规模下，向量库反而更慢。**

暴力检索在这点数据量上就是 174 次点积，微秒级；而 Chroma 每次 query 都有：
Python↔Rust 序列化、EF 检查、元数据反序列化。**开销是常数级，收益是 O(log n)**——数据量不够大时，常数压倒了对数。

> **所以"上向量库"不是技术升级，是规模决策。** 面试被问"为什么用/不用向量库"，这个回答是加分项。

**② 近似检索这次没造成任何损失。**

8/8 一致、recall 完全一样。因为 HNSW 在 `ef`/`M` 参数宽松时召回率接近 100%，小数据量下几乎等价于暴力。

规模上去了、参数调激进了，才会开始掉——那时候要用 `ef` 等参数换速度。

---

## 五、元数据过滤：这才是向量库真正的新能力

暴力检索做不到这件事：

```python
col.query(query_embeddings=[qv], n_results=3, where={"doc": "笔记A"})
col.query(query_embeddings=[qv], n_results=3, where={"year": {"$gte": 2026}})
```

**向量相似度 + 结构化条件同时生效。** 实测（3 条数据）：

```
无过滤 top3：      0.413 / 0.409 / 0.304   ← 跨文档混排
where doc=笔记A：   0.413 / 0.409          ← 只在笔记A里找
where year>=2026： 0.474 / 0.443          ← 年份过滤后重算
```

真实价值：

| 场景 | 怎么用 |
|---|---|
| 权限 | `where={"dept": user.dept}`，不同人看到不同资料 |
| 时效 | `where={"year": {"$gte": 2025}}`，不返回过期制度 |
| 版本 | `where={"version": latest}`，只查最新版 |
| 类型 | `where={"type": "table"}`，只查表格 |

> 有了过滤，**RAG 才从"搜索引擎"变成"业务系统"**。

---

## 六、CRUD：文档会变，索引必须能变

实测流程：

```
[增] upsert 3 条           → count = 3
[改] update d#0003 元数据   → {'doc': '笔记B', 'year': 2025, 'reviewed': True}
[删] delete(ids=["d#0002"]) → count = 2
[删] delete(where={"doc": "笔记B"}) → count = 1
```

为什么要关心：

- **文档更新** → 旧块必须失效，否则模型拿旧制度回答新问题（这是企业知识库最大的坑）
- **权限变更** → 改元数据即可，不用重建整库
- **增量更新** → upsert 同一个 id 覆盖，不用全量重编码（你现在的 `embed_build.py` 是全量，改一篇要重建全部）

---

## 七、Chroma vs Milvus

| | **Chroma** | **Milvus** |
|---|---|---|
| 定位 | 轻量嵌入式，开发和 POC | 分布式向量数据库，生产级 |
| 部署 | `pip install` 即用 | Docker / K8s 独立集群（含 etcd、MinIO） |
| 索引 | HNSW（默认） | HNSW / IVF_FLAT / IVF_PQ / DiskANN / GPU 索引等十余种 |
| 规模 | 万级 ~ 十万级 | 亿级 |
| 过滤 | `where` 简单算子（$eq/$gte/$in） | 布尔表达式 + 分区（partition） |
| 多租户 | collection | database / collection / partition 三级 |
| 运维成本 | 几乎为零 | 需要专门的人 |
| 适合 | 学习、原型、单机应用 | 生产、大团队、要高可用 |

### 一句话选型

```
< 10 万块      → 暴力检索就够，别急着上库
10 万 ~ 千万   → Chroma / Qdrant / pgvector
> 千万，或多租户 + 高可用 → Milvus
```

顺带：**pgvector** 值得记住——如果项目本来就有 PostgreSQL，"向量列 + SQL 过滤"能少维护一个组件，团队小的时候最实用。

---

## 八、踩到的平台坑（真实记录）

`chromadb 1.5.9` 在 Windows 上 `PersistentClient` 直接失败：

```
InternalError: error returned from database: (code: 14) unable to open database file
```

- `EphemeralClient()` 正常 → 说明不是依赖问题，是 rust 绑定打不开 sqlite 文件
- 目录已确认存在、路径 ASCII、权限正常
- 处置：代码里做成**自动降级到内存客户端**并打印警告；生产走 `HttpClient` 连独立服务

> 面试可以说的一句：「我实测过 Chroma 在 Windows 上的持久化有兼容问题，所以代码里做了降级，生产环境我建议用 HttpClient 连独立服务而不是依赖本地文件。」

---

## 九、验收清单

- [x] Chroma 三种客户端都写了（内存 / 持久化 / 远程）
- [x] 建库：174 块，编码 4.14s、写入 0.08s
- [x] 建库的 id 稳定（`文档名#序号`），支持 upsert 覆盖
- [x] 三个坑都处理：自传 embeddings、cosine 度量、稳定 id
- [x] 增删改查全部实测通过（upsert / update / delete by id / delete by where）
- [x] 元数据过滤实测（等值 + 数值区间）
- [x] 对比实验：延迟 23.1ms vs 153.4ms、一致性 8/8、recall 都是 75%
- [x] Milvus 差异表 + 选型阈值
- [x] Windows 持久化坑记录并降级

---

## 十、下一步（W3 最后一天）

向量库接好之后，RAG 的"检索"部分就完整了。接下来该做的是**生成侧**：

- 把 top-k 块 → prompt → LLM 的链路做成可配置（引用格式、拒答阈值）
- 或者补 **rerank 真模型**（现在还是词面重合度占位）
- 或者做**增量索引**（改一篇不用全量重编码）