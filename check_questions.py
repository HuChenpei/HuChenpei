"""check_questions.py —— 不调模型，只跑检索，算 recall@k

跑法：
    .\\.venv\\Scripts\\python.exe check_questions.py
    .\\.venv\\Scripts\\python.exe check_questions.py --k 5
    .\\.venv\\Scripts\\python.exe check_questions.py --chunker fixed
    .\\.venv\\Scripts\\python.exe check_questions.py --compare     # fixed vs heading 对比

它回答一个问题：**这 8 条问题，检索器到底找没找对地方？**

判定方式（关键，别改成靠感觉）：
    每题的 must_contain 是若干「必须在原文里出现」的锚点字符串。
    检索出 top-k 块之后，把这些块拼起来，看锚点还缺哪个 —— 缺了就是没找对。

    为什么不看"答得对不对"：那要调模型、要人评，成本高且不稳定。
    检索召回率是 RAG 唯一能自动、稳定、每天跑一遍的指标。

这一步不花钱、2 秒跑完，所以你可以每改一次分块策略就重跑一次。
"""

import json
import re
import sys
from pathlib import Path

import s03_rag as R

BASE = Path(__file__).resolve().parent
CORPUS = BASE / "data" / "rag" / "corpus"
QUESTIONS = BASE / "data" / "rag" / "questions.jsonl"


def load_corpus():
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(CORPUS.glob("*.txt"))]


def build_chunks(docs, chunker):
    fn = R.CHUNKERS[chunker]
    out = []
    for name, text in docs:
        for c in fn(text):
            out.append({"doc": name, "text": c})
    return out


def retrieve(texts, query, k, mode="hybrid"):
    """三种检索方式，方便对比。返回 [(chunk_idx, 分数)]。"""
    vi = R.VectorIndex(texts)
    bm = R.BM25(texts)

    if mode == "vector":
        return vi.search(query, k)
    if mode == "bm25":
        return bm.search(query, k)

    # hybrid：两路各召 12，RRF 融合后取前 k
    v = vi.search(query, 12)
    b = bm.search(query, 12)
    fused = R.rrf([v, b])[:k]
    return fused


def brief(text, n=40):
    return re.sub(r"\s+", " ", text).strip()[:n]


def evaluate(chunker="heading", k=3, mode="hybrid", verbose=True):
    docs = load_corpus()
    chunks = build_chunks(docs, chunker)
    texts = [c["text"] for c in chunks]
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    rows, total_recall = [], 0.0

    for q in questions:
        hits = retrieve(texts, q["question"], k, mode)
        joined = "\n".join(texts[i] for i, _ in hits)

        missing = [a for a in q["must_contain"] if a not in joined]
        hit = len(q["must_contain"]) - len(missing)
        recall = hit / len(q["must_contain"])

        # 这一题最"对"的那块排第几（用于看排序质量）
        first_rank = None
        for rank, (idx, _) in enumerate(hits, 1):
            if any(a in texts[idx] for a in q["must_contain"]):
                first_rank = rank
                break

        srcs = sorted({chunks[i]["doc"] for i, _ in hits})
        rows.append({
            "id": q["id"], "recall": recall, "missing": missing,
            "rank": first_rank, "srcs": srcs,
            "expect": q["source"],
        })
        total_recall += recall

        if verbose:
            flag = "OK  " if not missing else "MISS"
            r = f"#{first_rank}" if first_rank else "-"
            print(f"  [{flag}] {q['id']}  recall={recall:.0%}  首个命中位次={r:<2}  缺={missing or '无'}")
            print(f"         问题：{q['question']}")
            print(f"         期望出处：{q['source']}")
            print(f"         检索到：{', '.join(rows[-1]['srcs'])[:100]}")

    avg = total_recall / max(len(questions), 1)
    return avg, rows


def main():
    args = sys.argv[1:]
    k = 3
    chunker = "heading"
    mode = "hybrid"

    for i, a in enumerate(args):
        if a == "--k" and i + 1 < len(args):
            k = int(args[i + 1])
        elif a == "--chunker" and i + 1 < len(args):
            chunker = args[i + 1]
        elif a == "--mode" and i + 1 < len(args):
            mode = args[i + 1]

    if "--compare" in args:
        print("=" * 72)
        print("四种配置对比（同一个评测集）")
        print("=" * 72)
        print(f"\n{'配置':<38} {'recall@' + str(k):>10}")
        print("-" * 72)
        for ch in ("fixed", "heading"):
            for md in ("vector", "bm25", "hybrid"):
                avg, rows = evaluate(chunker=ch, k=k, mode=md, verbose=False)
                perfect = sum(1 for r in rows if r["recall"] == 1.0)
                print(f"{ch + ' + ' + md:<38} {avg:>9.0%}   ({perfect}/{len(rows)} 题全中)")
        return

    print("=" * 72)
    print(f"评测：chunker={chunker}  mode={mode}  k={k}")
    print("=" * 72)
    avg, rows = evaluate(chunker=chunker, k=k, mode=mode)

    perfect = sum(1 for r in rows if r["recall"] == 1.0)
    partial = sum(1 for r in rows if 0 < r["recall"] < 1)
    zero = sum(1 for r in rows if r["recall"] == 0)

    print("\n" + "-" * 72)
    print(f"recall@{k} 平均 {avg:.0%}   全中 {perfect} 题 / 部分命中 {partial} 题 / 全丢 {zero} 题")
    print("-" * 72)
    print("""
怎么用这个数字：
  · 改分块策略前后各跑一次，对比 recall —— 这就是消融实验（W4 的核心素材）。
  · 全丢的题先看 must_contain：锚点是不是写得太"死"（原文里其实是同义说法）。
  · 部分命中的题最值得看：说明检索到了相关文档，但没覆盖到关键句子 → 块切小了，或 rerank 排错了。""")


if __name__ == "__main__":
    main()