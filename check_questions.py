"""check_questions.py —— 不调模型，只跑检索，算 recall@k

跑法：
    .\\.venv\\Scripts\\python.exe check_questions.py
    .\\.venv\\Scripts\\python.exe check_questions.py --k 5
    .\\.venv\\Scripts\\python.exe check_questions.py --chunker fixed
    .\\.venv\\Scripts\\python.exe check_questions.py --compare   # six 配置对比

    # 换成真 embedding 再跑（Day 18）
    $env:EMBED_BACKEND="fastembed"
    .\\.venv\\Scripts\\python.exe check_questions.py --compare

它回答一个问题：**这 8 条问题，检索器到底找没找对地方？**

判定方式（关键，别改成靠感觉）：
    每题的 must_contain 是若干「必须在原文里出现」的锚点字符串。
    检索出 top-k 块之后，把这些块拼起来，看锚点还缺哪个 —— 缺了就是没找对。

性能注意（踩过的坑）：
    索引必须「一个配置建一次，所有问题复用」。
    早期版本把 VectorIndex 写在每题循环里，哈希时代看不出来，
    换成真 embedding 后 8 题 × 6 配置 = 48 次重建，直接卡到十几分钟。
"""

import json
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


def build_index(chunker):
    """建一次索引，供所有问题复用。（真 embedding 下这一步可能几秒到几十秒）"""
    docs = load_corpus()
    chunks = build_chunks(docs, chunker)
    texts = [c["text"] for c in chunks]
    return chunks, texts, R.VectorIndex(texts), R.BM25(texts)


def retrieve(vi, bm, query, k, mode="hybrid"):
    """在已建好的索引上检索。返回 [(chunk_idx, 分数)]。"""
    if mode == "vector":
        return vi.search(query, k)
    if mode == "bm25":
        return bm.search(query, k)

    v = vi.search(query, 12)
    b = bm.search(query, 12)
    return R.rrf([v, b])[:k]


def evaluate(chunker="heading", k=3, mode="hybrid", verbose=True, prebuilt=None):
    if prebuilt is None:
        prebuilt = build_index(chunker)
    chunks, texts, vi, bm = prebuilt

    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, total_recall = [], 0.0

    for q in questions:
        hits = retrieve(vi, bm, q["question"], k, mode)
        joined = "\n".join(texts[i] for i, _ in hits)

        missing = [a for a in q["must_contain"] if a not in joined]
        hit = len(q["must_contain"]) - len(missing)
        recall = hit / len(q["must_contain"])

        first_rank = None
        for rank, (idx, _) in enumerate(hits, 1):
            if any(a in texts[idx] for a in q["must_contain"]):
                first_rank = rank
                break

        srcs = sorted({chunks[i]["doc"] for i, _ in hits})
        rows.append({
            "id": q["id"], "recall": recall, "missing": missing,
            "rank": first_rank, "srcs": srcs, "expect": q["source"],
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
    k, chunker, mode = 3, "heading", "hybrid"
    for i, a in enumerate(args):
        if a == "--k" and i + 1 < len(args):
            k = int(args[i + 1])
        elif a == "--chunker" and i + 1 < len(args):
            chunker = args[i + 1]
        elif a == "--mode" and i + 1 < len(args):
            mode = args[i + 1]

    if "--compare" in args:
        print("=" * 72)
        print(f"六种配置对比（同一个评测集，k={k}）")
        print("=" * 72)
        print(f"\n{'配置':<38} {'recall@' + str(k):>10}")
        print("-" * 72)

        for ch in ("fixed", "heading"):
            pre = build_index(ch)          # 每种切法只建一次
            for md in ("vector", "bm25", "hybrid"):
                avg, rows = evaluate(chunker=ch, k=k, mode=md, verbose=False, prebuilt=pre)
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
  · 改分块或换 embedding 前后各跑一次 —— 这就是消融实验（W4 的素材）。
  · 全丢的题先看 must_contain：锚点是不是写得太"死"（原文里其实是同义说法）。
  · 部分命中的题最值得看：检索到了相关文档，但没覆盖关键句子 → 块切小了，或排序错了。""")


if __name__ == "__main__":
    main()