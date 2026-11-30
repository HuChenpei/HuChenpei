"""rag_min_practice.py —— 40 分钟练习：从空白写一个 30 行的最小 RAG 检索

规则：
    1. 只填空，不看 s03_rag.py（写完再对照）
    2. 每个 TODO 都有「对应 s03_rag.py 的第几行」，卡住时去翻那一行，别翻全文
    3. 写完运行 `python rag_min_practice.py`，它会自动跟参考答案对比

跑法：
    .\\.venv\\Scripts\\python.exe rag_min_practice.py

    # 写不出来时看看参考实现打成什么样（不看代码，只看输出）：
    .\\.venv\\Scripts\\python.exe rag_min_practice.py --peek

五步对应关系一览
    步 | 做什么        | 你的函数            | 参考实现（s03_rag.py）      | 行数
    ---+---------------+---------------------+-----------------------------+-----
    1  | 读文件        | load_texts()        | load_docs()                 | 8
    2  | 切块+重叠     | chunk()             | chunk_fixed()               | 13
    3  | 向量化        | my_embed()          | tokenize() + embed()        | 4 + 15
    4  | 余弦相似度    | my_cosine()         | cosine()                    | 2
    5  | 排序取 top3   | search()            | VectorIndex.search()        | 5
"""

import math
import re
import sys
import zlib
from pathlib import Path

CORPUS = Path(__file__).resolve().parent / "data" / "rag" / "corpus"
DIM = 512          # 向量维度：桶的数量
N_FILES = 3        # 只读 3 个文件，先跑通
SIZE = 200         # 每块字数
OVERLAP = 40       # 相邻块重叠字数


# ================================================================
# 步 1 · 读：把文本从磁盘拿进内存
#
#   对应 s03_rag.py:34  load_docs()
#   要点：只要 (文件名, 正文) 两样。文件名留着后面显示出处。
# ================================================================
def load_texts(limit=N_FILES):
    """返回 [(文件名, 正文), ...]，只取前 limit 个文件。"""
    # sorted 不能省：glob 的顺序是文件系统给的，不稳定。
    # 文件顺序一变，块的编号就全变了，第 5 步的下标对比必定失败。
    files = sorted(CORPUS.glob("*.txt"))[:limit]
    return [(p.stem, p.read_text(encoding="utf-8")) for p in files]


# ================================================================
# 步 2 · 切：把正文切成固定长度、相邻重叠的块
#
#   对应 s03_rag.py:45  chunk_fixed()
#   要点：step = size - overlap。这样第 i 块是 [i*step, i*step+size)。
#        重叠的作用：一句话被切断时，它至少完整地出现在前一块或后一块里。
# ================================================================
def chunk(text, size=SIZE, overlap=OVERLAP):
    """返回 [块文本, ...]。空块要丢掉。"""
    step = size - overlap          # 180：每次往前挪 180 字，但取 200 字 → 相邻块重叠 40 字
    out = []
    for i in range(0, len(text), step):
        piece = text[i : i + size].strip()
        if piece:                  # 切片越界不报错，只会产生很短的尾巴，判空丢掉
            out.append(piece)
    return out


# ================================================================
# 步 3 · 变：文字 → 512 维向量
#
#   对应 s03_rag.py:116  tokenize()   ← 中文没有空格，用「字符二元组」当 token
#   对应 s03_rag.py:122  embed()      ← crc32 打桶 + 归一化
#
#   为什么是二元组：中文分词麻烦，而相邻两字（"滑窗"、"口裁"）已经能表达局部结构。
#   为什么打桶：没有模型，只能用哈希把"词"映射到 0~511 的某个位置。
#   为什么归一化：归一化后，余弦 = 点积（省一次除法，也方便比较）。
# ================================================================
def my_tokenize(text):
    # 中文没有空格可切，用「相邻两个字」当 token：
    #   "滑窗裁剪" → ["滑窗", "窗裁", "裁剪"]
    # 先去掉所有空白并转小写，避免 "Tool_calls " 和 "tool_calls" 被当成两种东西。
    t = re.sub(r"\s+", "", text.lower())
    return [t[i : i + 2] for i in range(len(t) - 1)]


def my_embed(text, dim=DIM):
    """返回长度 dim 的 list[float]，模长为 1。"""
    vec = [0.0] * dim
    # crc32 把 token 映射到 0~dim-1 的某个桶；同一个 token 永远落在同一个桶。
    for g in my_tokenize(text):
        vec[zlib.crc32(g.encode()) % dim] += 1.0

    # 归一化：不做的话，长文本的向量模长更大，点积会被长度放大，
    # 余弦就不再是"方向相似度"了（这就是第 5 步那个破坏性实验要看的）。
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:                  # 空文本会走到这里，别除零
        return vec
    return [x / norm for x in vec]


# ================================================================
# 步 4 · 比：余弦相似度
#
#   对应 s03_rag.py:139  cosine()
#   要点：因为步 3 已经归一化，所以这里就是点积，一行搞定。
#        没有归一化时必须写成 dot / (|a|*|b|)。
# ================================================================
def my_cosine(a, b):
    # 因为 my_embed 已经归一化，两个向量模长都是 1，
    # 所以 cos = dot / (1*1) = dot，一行就够。
    # 没归一化时应该是：dot / (sqrt(Σa²) * sqrt(Σb²))
    return sum(x * y for x, y in zip(a, b))


# ================================================================
# 步 5 · 找：对所有块算分，排序，取前 k
#
#   对应 s03_rag.py:149  VectorIndex.search()
#   要点：这是"暴力检索"（flat index）。258 个块循环完全够；
#        100 万个块才需要 ANN 索引，但数学本质不变。
# ================================================================
def search(query, chunk_list, k=3):
    """返回 [(分数, 块下标), ...] 降序，长度 k。"""
    qv = my_embed(query)

    # 对每个块算一次相似度。这就是"暴力检索"（flat index）：
    # 258 块循环毫无压力；到百万级才需要 ANN 索引，但算的还是这个东西。
    scored = [(my_cosine(qv, my_embed(c)), i) for i, c in enumerate(chunk_list)]

    # 元组 (分数, 下标) 排序：分数相同才比下标，天然按分数降序。
    scored.sort(reverse=True)
    return [(score, idx) for score, idx in scored[:k]]


# ================================================================
# 以下不用写：自动对比 + 计分
# ================================================================
def _reference():
    """参考实现：直接用 s03_rag.py，输出同样的 top3 用来对比。"""
    import s03_rag as R

    docs = [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(CORPUS.glob("*.txt"))[:N_FILES]]
    chunks, meta = [], []
    for name, text in docs:
        for c in R.chunk_fixed(text, size=SIZE, overlap=OVERLAP):
            chunks.append(c)
            meta.append(name)
    vecs = [R.embed(c, DIM) for c in chunks]
    return docs, chunks, meta, vecs


def main():
    query = "流式响应下 tool_calls 为什么要拼接 arguments？"
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        query = sys.argv[1]

    if "--peek" in sys.argv:
        _, ref_chunks2, meta2, _ = _reference()
        import s03_rag as R

        vi = R.VectorIndex([c for c in ref_chunks2])
        print("参考答案的 top3（只给结果，不给你实现）：")
        for rank, (idx, score) in enumerate(vi.search(query, 3), 1):
            print(f"  [{rank}] {score:.3f}  [{meta2[idx]}] {ref_chunks2[idx][:56].strip()}…")
        return

    print("=" * 70)
    print("最小 RAG 检索 · 五步自检")
    print("=" * 70)

    ref_docs, ref_chunks, ref_meta, ref_vecs = _reference()
    print(f"\n参考实现的规模：{len(ref_docs)} 个文件，{len(ref_chunks)} 个块")

    # --- 逐步检查 ---
    results = {}

    try:
        mine = load_texts()
        ok = len(mine) == len(ref_docs)
        print(f"[步 1 读]     {'OK ' if ok else 'WARN'} 读到 {len(mine)} 个文件")
        results["1"] = ok
    except NotImplementedError as e:
        print(f"[步 1 读]     未完成（{e}）")
        results["1"] = False
        mine = []

    try:
        if mine:
            cs = []
            for _, text in mine:
                cs.extend(chunk(text))
            ok = len(cs) == len(ref_chunks)
            print(f"[步 2 切]     {'OK ' if ok else 'WARN'} 切出 {len(cs)} 块（参考 {len(ref_chunks)}）")
            results["2"] = ok
        else:
            raise NotImplementedError("依赖步 1")
    except NotImplementedError as e:
        print(f"[步 2 切]     未完成（{e}）")
        results["2"] = False

    try:
        v = my_embed(ref_chunks[0])
        norm = math.sqrt(sum(x * x for x in v))
        ok = abs(len(v) - DIM) == 0 and abs(norm - 1.0) < 1e-6
        print(f"[步 3 向量]   {'OK ' if ok else 'WARN'} 维度 {len(v)}，模长 {norm:.6f}"
              f"（应为 {DIM} 和 1.000000）")
        results["3"] = ok
    except NotImplementedError as e:
        print(f"[步 3 向量]   未完成（{e}）")
        results["3"] = False

    try:
        c = my_cosine(ref_vecs[0], ref_vecs[0])
        ok = abs(c - 1.0) < 1e-6
        print(f"[步 4 余弦]   {'OK ' if ok else 'WARN'} cos(自身, 自身) = {c:.6f}（应为 1.0）")
        results["4"] = ok
    except NotImplementedError as e:
        print(f"[步 4 余弦]   未完成（{e}）")
        results["4"] = False

    try:
        got = search(query, ref_chunks, k=3)
        got_idx = [i for _, i in got]
        ref = sorted(((R_cosine(ref_vecs, i, query), i) for i in range(len(ref_chunks))), reverse=True)[:3]
        ref_idx = [i for _, i in ref]
        ok = got_idx == ref_idx
        print(f"[步 5 检索]   {'OK ' if ok else 'WARN'} top3 下标 {got_idx}")
        print(f"              参考答案 {ref_idx}")
        if not ok:
            print("              → 下标不同，说明切块或向量有细微差异，先看前四步")
        results["5"] = ok
    except NotImplementedError as e:
        print(f"[步 5 检索]   未完成（{e}）")
        results["5"] = False

    # --- 打印结果 ---
    done = sum(1 for v in results.values() if v)
    print("\n" + "-" * 70)
    print(f"完成度 {done}/5")
    if done == 5:
        print(f"\n查询：{query}")
        for rank, (score, idx) in enumerate(search(query, ref_chunks, k=3), 1):
            print(f"  [{rank}] {score:.3f}  [{ref_meta[idx]}] {ref_chunks[idx][:56].strip()}…")
        print("\n五步全通。现在问自己：删掉步 3 的归一化，余弦会变成什么？")
    else:
        print("把没过的步骤补上。卡住时去 s03_rag.py 对应的那一行，别看全文。")
    print("-" * 70)


def R_cosine(vecs, idx, query):
    """辅助：给参考实现算分（放在这里避免顶部 import 影响你的阅读顺序）。"""
    import s03_rag as R
    return R.cosine(R.embed(query, DIM), vecs[idx])


if __name__ == "__main__":
    main()