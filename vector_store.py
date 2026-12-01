"""vector_store.py —— Day 19：向量库接入（Chroma）

跑法：
    .\\.venv\\Scripts\\python.exe vector_store.py            # 建库 + 对比 + 增删改查演示
    .\\.venv\\Scripts\\python.exe vector_store.py --compare  # 只跑：暴力检索 vs Chroma
    .\\.venv\\Scripts\\python.exe vector_store.py --crud     # 只跑：增删改查

三个问题的答案，都在这个文件里：
    1. 为什么要向量库？      暴力检索 O(n)，每次全量比对；向量库用 HNSW 近似索引，O(log n)
    2. 向量库改变了什么？    只改变"怎么快速找到"，不改变"相似度怎么算"
    3. 它会带来新问题吗？    会 —— 近似检索可能漏掉正确结果，要实测召回有没有掉

三个必须注意的坑（都写在代码注释里）：
    ① 必须传自己算的 embeddings，否则 Chroma 会偷偷用它内置的 all-MiniLM（英文模型）
    ② 距离度量必须显式设成 cosine，默认是 l2（平方欧氏），和你的余弦检索不是一回事
    ③ id 要自己定成稳定的（文档名+序号），否则没法 upsert 增量更新
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import chunker as CK

BASE = Path(__file__).resolve().parent
CHROMA_DIR = BASE / "data" / "rag" / "chroma"
QUESTIONS = BASE / "data" / "rag" / "questions.jsonl"

COLLECTION = "corpus"          # 集合名：类似关系库里的"表"


# ================================================================ 客户端
def get_client(persist=True):
    """三种客户端，对应三种部署形态。

        EphemeralClient()            纯内存，进程结束就没了 → 单测用
        PersistentClient(path)       落盘到目录，适合本地开发
        HttpClient(host, port)       连远程服务，适合生产（Milvus/Qdrant 也是这个角色）
    """
    import chromadb

    if not persist:
        return chromadb.EphemeralClient()

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return chromadb.PersistentClient(path=str(CHROMA_DIR))
    except Exception as e:  # noqa: BLE001
        # 实测：chromadb 1.5.9 在 Windows 上 PersistentClient 会报
        #   InternalError: error returned from database: (code: 14) unable to open database file
        # 原因是 rust 绑定打不开 sqlite 文件（EphemeralClient 反而正常）。
        # 生产环境不该依赖本地文件，应该连独立服务：
        #   chromadb.HttpClient(host="localhost", port=8000)   ← 先用 `chroma run` 起服务
        print(f"  [警告] 持久化客户端初始化失败：{type(e).__name__}: {str(e)[:70]}")
        print("        已退回内存客户端（本次数据不落盘）。生产应改用 HttpClient 连独立服务。")
        return chromadb.EphemeralClient()


def get_collection(client, name=COLLECTION, reset=False):
    """拿集合。注意两个参数：

        metadata={"hnsw:space": "cosine"}
            ← 坑 ②：不设的话默认 l2，返回的是平方欧氏距离，和余弦不能混用

        embedding_function=None
            ← 坑 ①：不传的话 Chroma 会用它内置的 all-MiniLM-L6-v2（英文小模型），
              中文效果差，而且和外面算的向量不是同一套坐标系
    """
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass

    try:
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
    except Exception:
        # 新版 Chroma 用 configuration 传 HNSW 参数
        try:
            return client.get_or_create_collection(
                name=name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
        except Exception:
            return client.get_or_create_collection(name=name, embedding_function=None)


# ================================================================ 建库
def make_ids(docs_of, texts):
    """id 必须稳定：同样的块永远得到同样的 id，upsert 才不会重复插入。

    坑 ③：如果这里用随机 uuid，"重建索引"就等于"重复插入"，库里会越堆越多。
    """
    counter = {}
    ids = []
    for doc in docs_of:
        i = counter.get(doc, 0)
        ids.append(f"{doc}#{i:04d}")
        counter[doc] = i + 1
    return ids


def build_store(strategy="recursive", reset=True, persist=True):
    from encoder import get_encoder

    docs = CK.load_corpus()
    idx_texts, _, docs_of = CK.build(strategy, docs)

    enc = get_encoder()
    print(f"编码器 {enc.name}（{enc.dim} 维）· 策略 {strategy} · {len(idx_texts)} 块")

    t0 = time.time()
    embeddings = enc.encode(idx_texts, batch_size=32)
    t_embed = time.time() - t0

    client = get_client(persist)
    col = get_collection(client, reset=reset)

    ids = make_ids(docs_of, idx_texts)
    metadatas = [
        {"doc": d, "idx": i, "chars": len(t), "strategy": strategy}
        for i, (d, t) in enumerate(zip(docs_of, idx_texts))
    ]

    t0 = time.time()
    col.upsert(ids=ids, embeddings=embeddings, documents=idx_texts, metadatas=metadatas)
    t_write = time.time() - t0

    print(f"  编码 {t_embed:.2f}s · 写入 {t_write:.2f}s · 库内条数 {col.count()}")
    return col, ids, idx_texts, docs_of, enc


# ================================================================ 查询
def query(col, enc, text, k=3, where=None):
    """检索。返回 [(id, 相似度, 文档内容, 元数据)]。

    Chroma 返回的是**距离**，不是相似度：
        cosine 距离 = 1 - 余弦相似度
        所以要 1 - distance 才是分数；l2 距离则没有这个关系（这也是坑 ②）。
    """
    qv = enc.encode_one(text)
    res = col.query(
        query_embeddings=[qv],
        n_results=k,
        where=where,                # ← 元数据过滤，向量库的杀手功能
        include=["documents", "metadatas", "distances"],
    )

    out = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append((cid, 1 - dist, doc, meta))
    return out


def show_hits(title, hits):
    print(f"\n{title}")
    for rank, (cid, score, doc, meta) in enumerate(hits, 1):
        head = " ".join(doc.split())[:52]
        print(f"  [{rank}] {score:.3f}  {cid:<28} {head}")


# ================================================================ 对比实验
def compare():
    """暴力检索 vs Chroma：结果是否一致、延迟差多少、召回有没有掉。

    这是 Day 19 最该做的实验：向量库是**近似**检索（HNSW），
    答案可能和暴力检索不同 —— 必须量化，不能假设"换库只是变快"。
    """
    import s03_rag as R

    print("=" * 78)
    print("暴力检索（flat） vs 向量库（HNSW 近似）")
    print("=" * 78)

    col, ids, idx_texts, docs_of, enc = build_store()
    vi = R.VectorIndex(idx_texts)          # 暴力版：每次都全量算余弦

    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    # --- 延迟 ---
    t_brute, t_chroma = [], []
    for q in questions:
        qv = enc.encode_one(q["question"])

        t0 = time.perf_counter()
        vi.search(q["question"], 3)
        t_brute.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        query(col, enc, q["question"], 3)
        t_chroma.append((time.perf_counter() - t0) * 1000)

    print(f"\n延迟（8 条查询，含编码）：暴力 {statistics.median(t_brute):.1f} ms · "
          f"Chroma {statistics.median(t_chroma):.1f} ms")
    print("  注意：258 块规模下暴力本来就很快，向量库的优势要到十万级才明显")

    # --- 结果一致性 ---
    print("\n结果一致性（top3 重合度）：")
    same = 0
    for q in questions:
        brute_idx = {i for i, _ in vi.search(q["question"], 3)}
        chroma_ids = [cid for cid, *_ in query(col, enc, q["question"], 3)]
        chroma_idx = {int(cid.split("#")[1]) for cid in chroma_ids}
        # 暴力检索的下标是全局序号，Chroma 的 idx 是每文档内序号，这里只比文档名
        brute_docs = {docs_of[i] for i in brute_idx}
        chroma_docs = {cid.split("#")[0] for cid in chroma_ids}
        if brute_docs == chroma_docs:
            same += 1

    print(f"  8 条里文档级完全一致：{same}/8")

    # --- 召回有没有掉 ---
    def recall_of(getter):
        total, perfect = 0.0, 0
        for q in questions:
            texts = getter(q)
            joined = "\n".join(texts)
            miss = [a for a in q["must_contain"] if a not in joined]
            total += 1 - len(miss) / len(q["must_contain"])
            if not miss:
                perfect += 1
        return total / len(questions), perfect

    r_brute, p_brute = recall_of(lambda q: [idx_texts[i] for i, _ in vi.search(q["question"], 3)])
    r_chroma, p_chroma = recall_of(lambda q: [d for _, _, d, _ in query(col, enc, q["question"], 3)])

    print(f"\nrecall@3：暴力 {r_brute:.0%}（全中 {p_brute}/8） · "
          f"Chroma {r_chroma:.0%}（全中 {p_chroma}/8）")
    if abs(r_brute - r_chroma) < 1e-9:
        print("  → 一致。规模小的时候，HNSW 基本等价于暴力检索（近似没造成损失）")
    else:
        print("  → 有差异。这就是近似检索的代价，规模越大、参数越激进，掉得越多")

    return col, enc


# ================================================================ 增删改查
def crud_demo():
    """向量库不是"只读索引"。真实业务里文档会更新、会删、权限会变。"""
    from encoder import get_encoder

    print("=" * 78)
    print("增删改查（CRUD）")
    print("=" * 78)

    enc = get_encoder()
    client = get_client(persist=False)      # 内存库，演示完不留痕
    col = get_collection(client, name="crud_demo", reset=True)

    docs = [
        ("d#0001", "滑窗裁剪：只保留最近 N 轮对话，简单但会丢早期信息。", {"doc": "笔记A", "year": 2026}),
        ("d#0002", "摘要压缩：把早期对话压缩成摘要，保留语义但会失真。", {"doc": "笔记A", "year": 2026}),
        ("d#0003", "RAG 的检索阶段包含向量检索与 BM25 两条线。", {"doc": "笔记B", "year": 2025}),
    ]
    ids = [d[0] for d in docs]
    texts = [d[1] for d in docs]
    metas = [d[2] for d in docs]
    col.upsert(ids=ids, embeddings=enc.encode(texts), documents=texts, metadatas=metas)
    print(f"\n[增] upsert 3 条 → count = {col.count()}")

    hits = query(col, enc, "怎么处理长对话", 3)
    show_hits("[查] 无过滤 top3：", hits)

    hits = query(col, enc, "怎么处理长对话", 3, where={"doc": "笔记A"})
    show_hits("[查] 元数据过滤 where={'doc':'笔记A'}：", hits)

    hits = query(col, enc, "长对话", 3, where={"year": {"$gte": 2026}})
    show_hits("[查] 数值过滤 where={'year': {'$gte': 2026}}：", hits)
    print("  ↑ 这就是向量库比裸索引强的地方：向量相似 + 结构化条件同时生效")

    col.update(ids=["d#0003"], metadatas=[{"doc": "笔记B", "year": 2025, "reviewed": True}])
    got = col.get(ids=["d#0003"], include=["metadatas"])
    print(f"\n[改] d#0003 元数据 → {got['metadatas'][0]}")

    col.delete(ids=["d#0002"])
    print(f"[删] 按 id 删 d#0002 → count = {col.count()}")

    col.delete(where={"doc": "笔记B"})
    print(f"[删] 按条件删 where={{'doc':'笔记B'}} → count = {col.count()}")

    print("""
为什么要关心 CRUD：
  · 文档更新 → 旧块必须失效（否则模型拿旧制度回答新问题）
  · 权限变更 → 元数据过滤直接挡住，不用重建整个库
  · 增量更新 → upsert 同一个 id 就覆盖，不用全量重编码""")


def main():
    args = sys.argv[1:]

    if "--crud" in args:
        crud_demo()
        return

    if "--compare" in args:
        compare()
        return

    col, enc = compare()
    print()
    crud_demo()

    print("\n" + "=" * 78)
    print("向量库 vs 暴力检索，一句话总结")
    print("=" * 78)
    print("""
  暴力检索：遍历所有向量，算 N 次余弦，精确但 O(n)
  向量库：  建 HNSW 图，跳着找近似最近邻，O(log n)，代价是可能漏

  向量库**不改变相似度的定义**（还是余弦），它改变的是"怎么快速找到"。
  真正带来新能力的是两样：元数据过滤（结构化条件 + 向量同时生效）、增量 CRUD。
  所以选型别看"快多少倍"，看"要不要过滤、要不要更新、数据量到没到百万级"。""")


if __name__ == "__main__":
    main()