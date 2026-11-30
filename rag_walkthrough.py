"""rag_walkthrough.py —— RAG 六环节，一步一步看中间数据

跑法：
    .\\.venv\\Scripts\\python.exe rag_walkthrough.py

它不调模型、不花钱（只在最后一步拼出 prompt 给你看，不发出去）。
目的只有一个：**让每一环节的输入输出都变成你能看见的东西**。

为什么要这么学：
    "RAG 是把文档切块、向量化、检索、拼进 prompt" —— 这句话你早就会背了。
    但真到写代码时，你会卡在具体的地方：
        · 切出来的一块到底多长？
        · 向量长什么样？
        · 向量分 0.31 和 BM25 分 8.4 谁更可信？
        · 最后塞给模型的 prompt 到底长什么样？
    这个脚本就是回答这四个问题的。

依赖 s03_rag.py 的部件（分块/向量/BM25/RRF/rerank），不重复造。
"""

import re
import sys
from pathlib import Path

import s03_rag as R

BASE = Path(__file__).resolve().parent
CORPUS = BASE / "data" / "rag" / "corpus"


def load_corpus():
    """读 Day 16 清洗后的语料。返回 [(文件名, 正文)]。"""
    docs = []
    for p in sorted(CORPUS.glob("*.txt")):
        docs.append((p.stem, p.read_text(encoding="utf-8")))
    return docs


def build_chunks(docs, chunker="heading"):
    """切块，同时记住每块来自哪个文件 —— 后面要显示出处，也要算引用。"""
    fn = R.CHUNKERS[chunker]
    out = []
    for name, text in docs:
        for c in fn(text):
            out.append({"doc": name, "text": c})
    return out


def brief(text, n=60):
    body = re.sub(r"\s+", " ", text).strip()
    return body[:n]


def find_broken_fence(docs):
    """确定性地演示一次「硬切劈开代码块」。

    做法：找语料里最长的那个围栏代码块，取它的中点，
    算出哪个 chunk 覆盖这个中点 —— 那两块必然一块 "有开头没结尾"、一块 "有结尾没开头"。
    比靠奇偶性猜更可靠（chunk_fixed 带 overlap，围栏会在相邻块里重复出现）。
    """
    size, overlap = 220, 40
    step = size - overlap

    best = None
    for name, text in docs:
        for m in re.finditer(r"```[^\n]*\n.*?```", text, re.S):
            if best is None or len(m.group(0)) > len(best[2]):
                best = (name, text, m.group(0), m.start() + len(m.group(0)) // 2)

    if not best:
        return None

    name, text, block, mid = best
    chunks = R.chunk_fixed(text)
    i = mid // step
    if i + 1 >= len(chunks):
        i = max(0, len(chunks) - 2)
    return name, i, chunks[i], chunks[i + 1]


def hr(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ================================================================ 0
def step0_read(docs):
    hr("环节 0 · 读：语料长什么样")
    total = sum(len(t) for _, t in docs)
    print(f"  文件数 {len(docs)}，总字符 {total:,}\n")
    for name, text in docs:
        print(f"    {name:<34s} {len(text):>7,} 字符  {len(text.splitlines()):>5} 行")
    print("""
  观察点：
    · 这就是你全部的"知识来源"。RAG 永远回答不出这里没有的东西。
    · 文件名的 stem 就是后面引用里要出现的"出处"，所以命名要能读。""")


# ================================================================ 1
def step1_chunk(docs):
    hr("环节 1 · 切：两种切法，差别在哪")
    fixed = build_chunks(docs, "fixed")
    heading = build_chunks(docs, "heading")

    for name, chunks in (("fixed（按字数硬切）", fixed), ("heading（按标题切）", heading)):
        lens = [len(c["text"]) for c in chunks]
        print(f"  {name:<22} {len(chunks):>4} 块 · 平均 {sum(lens) // len(lens):>4} 字"
              f" · 最长 {max(lens):>5} · 最短 {min(lens)}")

    print("\n  ← 硬切会把什么切坏？（拿语料里最长的代码块，取中点看它落在哪两块）")
    broken = find_broken_fence(docs)
    if broken:
        name, idx, c1, c2 = broken
        print(f"    文件：{name}")
        print(f"    第 {idx} 块 尾部：…{brief(c1[-110:], 110)}")
        print(f"    第 {idx + 1} 块 开头：{brief(c2, 110)}…")
        print("    → 围栏的开头在一块、结尾在下一块。任何一块单独给模型看，都是半截代码。")
    else:
        print("    语料里没有围栏代码块，跳过")

    print("\n  ← heading 切出来的块带「面包屑前缀」，看一眼：")
    sample = next((c for c in heading if c["text"].startswith("[")), heading[0])
    print(f"    来自 {sample['doc']}：")
    print("    " + sample["text"][:160].replace("\n", "\n    "))

    print("""
  观察点：
    · 块太小 → 检索到的片段缺上下文，模型答不完整
    · 块太大 → 一个块里混了多个主题，向量被"平均"掉，谁都匹配不准
    · 前缀（[文件 > 章节]）是免费提分项：它让孤立的一块也知道自己在说什么""")


# ================================================================ 2
def step2_vector(docs):
    hr("环节 2 · 变：向量长什么样，它到底懂不懂语义")
    chunks = build_chunks(docs, "heading")
    texts = [c["text"] for c in chunks]

    v = R.embed(texts[0])
    print(f"  一个块 → {len(v)} 维向量，前 8 维：{[round(x, 3) for x in v[:8]]}")
    print(f"  归一化检查：长度 = {sum(x * x for x in v) ** 0.5:.4f}（应该接近 1.0）")

    print("\n  现在验证「它没有语义」，只看字面：")
    pairs = [
        ("滑窗裁剪", "滑窗裁剪"),      # 完全相同
        ("滑窗裁剪", "摘要压缩"),      # 中文里相关，但字面不同
        ("学分", "总学分"),            # 包含关系
        ("RAG", "检索增强生成"),        # 中英/全称
    ]
    for a, b in pairs:
        s = R.cosine(R.embed(a), R.embed(b))
        print(f"    cos({a!r:<10}, {b!r:<10}) = {s:.3f}")

    print("""
  观察点（这是整节课最重要的认知）：
    · 前两个几乎是 0：同义/相关的词，哈希向量完全匹配不上。
    · 哈希向量的本质是"字符二元组重合度"，不是语义。
    · 所以它只能用来【验证管道通不通】，要真效果必须换 bge-m3 这类模型：
          from sentence_transformers import SentenceTransformer
          _m = SentenceTransformer("BAAI/bge-m3")
          embed = lambda t: _m.encode(t, normalize_embeddings=True).tolist()
      换完立刻看得出来：「滑窗裁剪 vs 摘要压缩」的相似度会从 0 变成 0.6+。""")


# ================================================================ 3
def step3_retrieve(docs, query):
    hr(f"环节 3 · 找：两条检索线，分数根本不是一个量纲\n  查询：{query}")
    chunks = build_chunks(docs, "heading")
    texts = [c["text"] for c in chunks]

    vi = R.VectorIndex(texts)
    bm = R.BM25(texts)

    vec_hits = vi.search(query, 5)
    bm_hits = bm.search(query, 5)

    print("\n  向量检索 top5（分数 0~1，越高越像）：")
    for rank, (idx, score) in enumerate(vec_hits, 1):
        print(f"    {rank}. {score:.3f}  [{chunks[idx]['doc']}] {brief(texts[idx], 46)}")

    print("\n  BM25 检索 top5（分数 0~20+，可无限大）：")
    for rank, (idx, score) in enumerate(bm_hits, 1):
        print(f"    {rank}. {score:>6.2f}  [{chunks[idx]['doc']}] {brief(texts[idx], 46)}")

    print("""
  观察点：
    · 两边的分数不能直接比：0.31 和 8.42 谁更可信？说不清。
    · 向量擅长"意思相近"，BM25 擅长"字面对得上"（人名、编号、参数名）。
    · 所以工业界几乎都是混着用 —— 但混之前要先解决量纲问题，见下一环节。""")
    return chunks, texts, vec_hits, bm_hits


# ================================================================ 4
def step4_fuse(chunks, texts, vec_hits, bm_hits):
    hr("环节 4 · 融合：RRF 只比排名，不比分数")
    fused = R.rrf([vec_hits, bm_hits])
    print("  RRF 公式：score(d) = Σ 1 / (60 + rank_i(d))\n")
    for rank, (idx, score) in enumerate(fused[:6], 1):
        in_v = any(i == idx for i, _ in vec_hits)
        in_b = any(i == idx for i, _ in bm_hits)
        tags = ("向量" if in_v else "") + ("+BM25" if in_b else "")
        print(f"    {rank}. {score:.5f}  <{tags:<8}> [{chunks[idx]['doc']}] {brief(texts[idx], 40)}")

    print("""
  观察点：
    · 两条线都排前面的块，RRF 分会更高 —— 这叫"共识加分"。
    · 只被一条线找到的也不会被丢掉，只是排后面。
    · 为什么不用加权求和？因为要先归一化、再调权重，两个超参都得试，
      而 RRF 一个参数（k=60）就够，还基本不用调。""")


# ================================================================ 5
def step5_rerank(chunks, texts, fused, query):
    hr("环节 5 · 排：粗召回 12 个，精排留 3 个")
    cands = [(i, texts[i]) for i, _ in fused[:12]]
    top3 = R.rerank(query, cands, top_n=3)

    print("  重排（这里是词面重合度占位版，真实用的是 cross-encoder）：")
    for rank, (idx, text) in enumerate(top3, 1):
        print(f"    {rank}. [{chunks[idx]['doc']}] {brief(text, 52)}")

    print("""
  观察点：
    · 粗召回要"全"（宁多勿漏），精排要"准"（只留最有用的）。
    · 本文件用的是词面重合度，是假的 cross-encoder；真实版本慢但准得多。
    · 这就是为什么 RAG 的延迟大头常在 rerank 上。""")


# ================================================================ 6
def step6_prompt(chunks, top_hits, query):
    hr("环节 6 · 喂：最后真正发给模型的东西长什么样")
    print("  system：")
    print("    只根据【资料】回答，不要使用你自己的知识。")
    print("    每个结论后面用 [编号] 标注来源。")
    print("    资料里没有答案就回答「根据现有资料无法回答」，不要编造。\n")

    print("  user：")
    print("    【资料】")
    for n, (idx, text) in enumerate(top_hits, 1):
        one_line = re.sub(r"\s+", " ", text).strip()
        print(f"    [{n}] ({chunks[idx]['doc']}) {one_line[:90]}...")
    print(f"    【问题】{query}")

    print("""
  观察点：
    · 编号 [1][2][3] 不是为了好看，是为了让模型能引用，也方便你做溯源。
    · 「不要编造」这句必须写，否则模型会拿自己的知识补空 —— 那就不叫 RAG 了。
    · 到这里 RAG 就结束了：模型拿到的输入里，只有这几段是"新知识"，
      其余全是它本来就有的能力。""")


def main():
    if not CORPUS.exists():
        sys.exit(f"找不到 {CORPUS}，先跑 docparse.py")

    docs = load_corpus()
    query = sys.argv[1] if len(sys.argv) > 1 else "流式响应下 tool_calls 为什么要拼接 arguments？"

    step0_read(docs)
    step1_chunk(docs)
    step2_vector(docs)
    chunks, texts, vec_hits, bm_hits = step3_retrieve(docs, query)
    fused = R.rrf([vec_hits, bm_hits])
    step4_fuse(chunks, texts, vec_hits, bm_hits)
    top3 = R.rerank(query, [(i, texts[i]) for i, _ in fused[:12]], top_n=3)
    step5_rerank(chunks, texts, fused, query)
    step6_prompt(chunks, top3, query)

    print("\n" + "=" * 72)
    print("跑完了。想换问题：python rag_walkthrough.py \"你的问题\"")
    print("想验证效果：python check_questions.py")
    print("=" * 72)


if __name__ == "__main__":
    main()