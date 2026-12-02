"""exp_overlap.py —— 验证：structured 的高 recall 是"边界好"还是"40 字重叠"带来的？

Day 17 时留下的假设：
    structured 切分（chunk_by_heading）在无标题 docx 上会退化成硬切，
    但它带着 40 字重叠，而 recursive 没有重叠。
    所以 structured 的 81% 可能主要来自重叠 —— 重叠让锚点更容易落在某一块里。

检验方法：
    给 recursive 加上同样的 40 字重叠，其余不变，重跑同一套 8 题评测。
    如果 recall 追平 81%，说明差距来自重叠而不是切法本身。

跑法：
    .\\.venv\\Scripts\\python.exe exp_overlap.py
"""

import json
import os
import re
from pathlib import Path

import chunker as CK
import s03_rag as R

BASE = Path(__file__).resolve().parent
QUESTIONS = BASE / "data" / "rag" / "questions.jsonl"


def chunk_recursive_overlap(text, size=400, overlap=40):
    """recursive 切完后再做一次"重叠拼接"：相邻块共享 overlap 个字符。

    实现方式：取上一块的尾部 overlap 字符，拼到下一块开头。
    这是对"重叠"最直接的控制变量法 —— 切法不变，只加重叠。
    """
    base = CK.chunk_recursive(text, size=size)
    if overlap <= 0:
        return base

    out = []
    for i, cur in enumerate(base):
        if i == 0:
            out.append(cur)
        else:
            tail = base[i - 1][-overlap:]
            out.append((tail + cur).strip())
    return out


def evaluate(chunk_fn, docs, questions, k=3, mode="hybrid"):
    idx_texts, docs_of = [], []
    for name, text in docs:
        for c in chunk_fn(text):
            idx_texts.append(c)
            docs_of.append(name)

    vi = R.VectorIndex(idx_texts)
    bm = R.BM25(idx_texts)

    total, perfect = 0.0, 0
    for q in questions:
        if mode == "hybrid":
            v = vi.search(q["question"], 12)
            b = bm.search(q["question"], 12)
            hits = R.rrf([v, b])[:k]
        else:
            hits = bm.search(q["question"], k)

        joined = "\n".join(idx_texts[i] for i, _ in hits)
        miss = [a for a in q["must_contain"] if a not in joined]
        total += 1 - len(miss) / len(q["must_contain"])
        if not miss:
            perfect += 1

    frag = sum(1 for t in idx_texts if len(t) < 100)
    return {
        "blocks": len(idx_texts),
        "recall": total / len(questions),
        "perfect": perfect,
        "frag_rate": frag / len(idx_texts),
    }


def main():
    docs = CK.load_corpus()
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    cases = [
        ("structured（原版，含 40 字重叠）", lambda t: CK.chunk_structured(t)),
        ("recursive（无重叠）", lambda t: CK.chunk_recursive(t)),
        ("recursive + 40 字重叠", lambda t: chunk_recursive_overlap(t, 400, 40)),
        ("recursive + 100 字重叠", lambda t: chunk_recursive_overlap(t, 400, 100)),
    ]

    print("=" * 84)
    print("假设检验：structured 的优势来自「边界」还是「重叠」？")
    print("=" * 84)
    print(f"{'方案':<32}{'块数':>6}{'recall@3':>11}{'全中':>7}{'碎片率':>9}")
    print("-" * 84)

    rows = []
    for label, fn in cases:
        r = evaluate(fn, docs, questions)
        rows.append((label, r))
        print(f"{label:<32}{r['blocks']:>6}{r['recall']:>10.0%}"
              f"{r['perfect']:>5}/8{r['frag_rate']:>8.0%}")

    print("-" * 84)
    s = rows[0][1]["recall"]
    r0 = rows[1][1]["recall"]
    r40 = rows[2][1]["recall"]
    print(f"""
结论：
  structured {s:.0%} · recursive 无重叠 {r0:.0%} · recursive+40重叠 {r40:.0%}

  · 如果「recursive+40重叠」≈ structured → 差距主要来自重叠，而不是切法
  · 如果仍明显低于 structured   → 说明切法（标题边界）本身也贡献了收益
""")


if __name__ == "__main__":
    main()