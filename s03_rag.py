"""s03 —— 阶段三：从零搭一个 RAG，四个开关逐个打开。

对应计划表：W3–W4（2026-11-16 ~ 11-29）

跑法：
    python s03_rag.py            # 纯检索，不花钱，不用 API Key
    python s03_rag.py --answer   # 加上生成，需要 API Key

这个文件的核心不是「能问答」，而是「能对比」。
四个开关（分块方式 / 混合检索 / RRF / 重排）每次只开一个，
用 s04_eval.py 量出收益——这就是你简历上那行数字的来源。

为什么要自己实现 embedding 和 BM25？
    因为你需要看清「检索」到底是什么，而不是 `vectorstore.similarity_search()` 一行调过去。
    这里的 embedding 是离线版（字符 n-gram 哈希），不花钱、不下载模型，
    先把链路跑通。等链路通了，再把 embed() 换成 bge-m3，只需改一个函数。

TODO 全部做完，再换成真实向量库和真实 embedding。
"""

import json
import math
import os
import re
import sys
import zlib
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
EMBED_DIM = 512


# ================================================================ 1. 读文档
def load_docs():
    docs = []
    for fn in sorted(os.listdir(DATA_DIR)):
        if not fn.endswith(".md"):
            continue
        with open(os.path.join(DATA_DIR, fn), encoding="utf-8") as f:
            docs.append((fn, f.read()))
    return docs


# ================================================================ 2. 分块
def chunk_fixed(text, size=220, overlap=40):
    """最笨的切法：按字数硬切。

    问题：会把一句话、一张表、一个代码块从中间劈开。
    但它是最好的对照组——所有优化都要跟它比。
    """
    chunks = []
    step = size - overlap
    for i in range(0, len(text), step):
        piece = text[i : i + size].strip()
        if piece:
            chunks.append(piece)
    return chunks


def chunk_by_heading(text, max_len=400):
    """按 Markdown 标题切，标题作为每个块的「面包屑前缀」。

    为什么加前缀？因为块被切出来之后，「## 学分要求」这个上下文就丢了，
    模型看到一堆数字不知道在说什么。前缀能让检索和生成都更准。

    ⚠️ 必须跟踪代码块状态：
        代码里的注释也是以 # 开头的（`# 按 tool_calls 顺序取结果`），
        如果无脑匹配 ^#{1,4}\\s，注释会被当成标题，面包屑全错，
        而且块会在注释行上被劈开 —— 这是实测出来的 bug。
    """
    chunks = []
    heading_stack = []
    buf = []
    in_fence = False          # 是否处在 ``` 围栏内

    def flush():
        if buf:
            body = "\n".join(buf).strip()
            if body:
                prefix = " > ".join(heading_stack[-2:])
                chunks.append(f"[{prefix}]\n{body}" if prefix else body)
            buf.clear()

    for line in text.splitlines():
        # 围栏开关：``` 本身不算标题，但要留在正文里（后面还要用）
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue

        m = None if in_fence else re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush()
            level = len(m.group(1))
            heading_stack = heading_stack[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()

    # 太长的块再切一刀（保留前缀）
    out = []
    for c in chunks:
        if len(c) <= max_len:
            out.append(c)
        else:
            head, _, body = c.partition("\n")
            for i in range(0, len(body), max_len - 40):
                out.append(f"{head}\n{body[i : i + max_len - 40]}")
    return out


CHUNKERS = {"fixed": chunk_fixed, "heading": chunk_by_heading}


# ================================================================ 3. Embedding
def tokenize(text):
    """中文没有空格，这里用「字符二元组」当 token，效果意外地不差。"""
    t = re.sub(r"\s+", "", text.lower())
    return [t[i : i + 2] for i in range(len(t) - 1)]


def embed(text, dim=EMBED_DIM):
    """离线哈希 embedding：把 n-gram 用 crc32 打进固定维度的桶里，再归一化。

    缺点：没有语义，同义词匹配不上。
    优点：零成本、确定性、能立刻验证整条链路。

    Day 18 起：接上了 encoder.py 的接口。
        默认仍是哈希（EMBED_BACKEND=hash），保证历史数字可复现；
        想换真模型：
            $env:EMBED_BACKEND="fastembed"     # 本地 bge-small-zh
            $env:EMBED_BACKEND="api"           # OpenAI 兼容接口
        换完重跑 check_questions.py --compare 就知道提升多少。
    """
    enc = _get_encoder()
    if enc is not None:
        return enc.encode_one(text)

    vec = [0.0] * dim
    for g in tokenize(text):
        vec[zlib.crc32(g.encode()) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


_ENCODER = None


def _get_encoder():
    """惰性加载编码器。默认 hash；加载失败时静默退回 hash，不让整条链路崩。"""
    global _ENCODER
    if _ENCODER is None:
        backend = os.getenv("EMBED_BACKEND", "hash")
        if backend == "hash":
            _ENCODER = False        # 用 False 表示"明确用哈希"
        else:
            try:
                from encoder import get_encoder
                _ENCODER = get_encoder(backend)
            except Exception as e:  # noqa: BLE001
                print(f"  [警告] 编码器加载失败，退回哈希：{type(e).__name__}: {e}")
                _ENCODER = False
    return None if _ENCODER is False else _ENCODER


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


# ================================================================ 4. 向量检索
class VectorIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        enc = _get_encoder()
        if enc is not None:
            self.vecs = enc.encode(list(chunks), batch_size=32)   # 真模型要批量，逐条太慢
        else:
            self.vecs = [embed(c) for c in chunks]

    def search(self, query, k=5):
        qv = embed(query)
        scored = [(cosine(qv, v), i) for i, v in enumerate(self.vecs)]
        scored.sort(reverse=True)
        return [(i, s) for s, i in scored[:k]]


# ================================================================ 5. BM25
class BM25:
    """关键词检索。向量补语义，BM25 补精确词（编号、人名、型号、代码）。"""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c) for c in chunks]
        self.df = Counter()
        for d in self.docs:
            self.df.update(set(d))
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.n, 1)

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query, k=5):
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            dl = len(d)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf(t) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                )
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(i, s) for s, i in scores[:k]]


# ================================================================ 6. 融合
def rrf(rankings, k=60):
    """Reciprocal Rank Fusion：只用排名，不用分数。

    score(d) = Σ 1 / (k + rank_i(d))

    为什么好用？因为向量分和 BM25 分的量纲完全不同（0~1 vs 0~20），
    直接加权求和要归一化、要调权重。RRF 只看「排第几」，天然免疫这个问题。
    """
    fused = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


# ================================================================ 7. 重排
def rerank(query, candidates, top_n=3):
    """占位版重排：用词面重合度打分。

    真实做法（TODO 加餐）：cross-encoder，把 (query, chunk) 拼起来过一遍模型，
    拿到一个相关性分数。精度远高于向量，但每对都要前向一次，慢。

    from sentence_transformers import CrossEncoder
    _r = CrossEncoder("BAAI/bge-reranker-base")
    def rerank(query, candidates, top_n=3):
        pairs = [(query, text) for _, text in candidates]
        scores = _r.predict(pairs)
        ...
    """
    q = set(tokenize(query))
    scored = []
    for idx, text in candidates:
        t = set(tokenize(text))
        overlap = len(q & t) / (len(q) or 1)
        scored.append((overlap, idx, text))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [(i, t) for _, i, t in scored[:top_n]]


# ================================================================ 8. 组装
class Pipeline:
    def __init__(self, chunker="heading", hybrid=True, use_rrf=True, use_rerank=False):
        docs = load_docs()
        self.chunks = []
        for name, text in docs:
            for j, c in enumerate(CHUNKERS[chunker](text)):
                self.chunks.append(c)
        self.vector = VectorIndex(self.chunks)
        self.bm25 = BM25(self.chunks)
        self.hybrid = hybrid
        self.use_rrf = use_rrf
        self.use_rerank = use_rerank

    def retrieve(self, query, k=3, recall_n=12):
        if not self.hybrid:
            hits = self.vector.search(query, recall_n)
            return [(i, self.chunks[i]) for i, _ in hits[:k]]

        v = self.vector.search(query, recall_n)
        b = self.bm25.search(query, recall_n)

        if self.use_rrf:
            fused = rrf([v, b])[:recall_n]
        else:
            # 对比组：直接加权求和（需要归一化，调权重，很麻烦）
            def norm(hits):
                mx = max((s for _, s in hits), default=1) or 1
                return {i: s / mx for i, s in hits}

            nv, nb = norm(v), norm(b)
            merged = {i: 0.5 * nv.get(i, 0) + 0.5 * nb.get(i, 0) for i in set(nv) | set(nb)}
            fused = sorted(merged.items(), key=lambda x: -x[1])[:recall_n]

        cands = [(i, self.chunks[i]) for i, _ in fused]
        if self.use_rerank:
            return rerank(query, cands, k)
        return cands[:k]

    def answer(self, query, k=3):
        from common import chat, text_of

        hits = self.retrieve(query, k=k)
        context = "\n\n".join(f"[{n + 1}] {t}" for n, (_, t) in enumerate(hits))
        messages = [
            {
                "role": "system",
                "content": (
                    "只根据【资料】回答，不要使用你自己的知识。"
                    "每个结论后面用 [编号] 标注来源。"
                    "资料里没有答案就回答「根据现有资料无法回答」，不要编造。"
                ),
            },
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】{query}"},
        ]
        return text_of(chat(messages, temperature=0)), hits


# ================================================================ 9. 演示
def brief(text, n=40):
    """把块的面包屑前缀去掉，只显示正文开头，方便肉眼对比。"""
    body = re.sub(r"^\[[^\]]*\]\s*", "", text).strip()
    body = re.sub(r"\s+", " ", body)
    return body[:n]


def show(pipeline, query, k=3):
    print(f"\n查询：{query}")
    for n, (idx, text) in enumerate(pipeline.retrieve(query, k=k), start=1):
        print(f"  [{n}] chunk#{idx}  {brief(text, 60)}...")


if __name__ == "__main__":
    print("=" * 66)
    print("对照实验（同一个 query，四种配置）")
    print("=" * 66)

    configs = [
        ("只用向量", dict(hybrid=False)),
        ("向量+BM25 加权求和", dict(hybrid=True, use_rrf=False)),
        ("向量+BM25 + RRF", dict(hybrid=True, use_rrf=True)),
        ("+ 重排", dict(hybrid=True, use_rrf=True, use_rerank=True)),
    ]
    queries = [
        "毕业需要修满多少学分？",
        "专业实习最少多长时间？",
        "创新学分怎么获得？",
    ]

    for q in queries:
        print(f"\n{'─' * 66}\n查询：{q}")
        for name, cfg in configs:
            p = Pipeline(**cfg)
            hits = p.retrieve(q, k=2)
            print(f"  {name:<22}", end=" → ")
            print(" | ".join(brief(h[1], 34) for h in hits))

    if "--answer" in sys.argv:
        print("\n" + "=" * 66)
        print("带引用的生成")
        print("=" * 66)
        p = Pipeline(chunker="heading", hybrid=True, use_rrf=True, use_rerank=True)
        for q in queries:
            ans, hits = p.answer(q)
            print(f"\nQ: {q}\nA: {ans}")

    print("\n" + "=" * 66)
    print("过 W3/W4 的自检三问：")
    print("  1. 为什么 heading 分块要加「面包屑前缀」？去掉再跑一次对比。")
    print("  2. RRF 里 k=60 调大调小分别会怎样？")
    print("  3. 你的 embedding 是字符 n-gram，那「学分」和「需修满多少分」为什么还能匹配上？")
    print("=" * 66)
