"""rag_e2e.py —— Day 20：基础 RAG 端到端跑通 + 记录 baseline

链路：召回 top-k → 拼 prompt → 调模型生成 → 记录指标

跑法：
    .\\.venv\\Scripts\\python.exe rag_e2e.py                 # 跑 baseline，输出表格
    .\\.venv\\Scripts\\python.exe rag_e2e.py --k 5           # 改召回数量
    .\\.venv\\Scripts\\python.exe rag_e2e.py --chunker structured
    .\\.venv\\Scripts\\python.exe rag_e2e.py --mode bm25

产出：
    data/rag/baseline.md      可读的 baseline 表（带配置指纹）
    data/rag/baseline.json    原始记录（答案全文、token、耗时），用于日后对比

为什么 baseline 要记"配置指纹"：
    以后你会改分块、改 embedding、改 k、改 prompt。如果 baseline 只记"分数"，
    三个月后你根本不知道那个 75% 是在什么配置下跑出来的 —— 对比就失效了。
"""

import json
import os
import sys
import time
from pathlib import Path

import chunker as CK
import s03_rag as R
import common
from common import chat, cost_of, text_of

BASE = Path(__file__).resolve().parent
QUESTIONS = BASE / "data" / "rag" / "questions.jsonl"
OUT_DIR = BASE / "data" / "rag"

PROMPT_VERSION = "v1"

SYSTEM = """只根据【资料】回答，不要使用你自己的知识。
每个结论后面用 [编号] 标注来源，编号必须来自资料里给出的编号。
资料里没有答案就直接回答「根据现有资料无法回答」，不要猜测、不要补全。"""

USER_TMPL = """【资料】
{context}

【问题】{question}"""

# --- 拒答对照组：这两条在语料里绝对没有答案 ---
NEGATIVE = [
    ("n1", "华南师范大学图书馆周末几点闭馆？"),
    ("n2", "2027 年 AI 工程师的平均年薪是多少？"),
]


def build_index(chunker="recursive", mode="hybrid"):
    docs = CK.load_corpus()
    idx_texts, _, docs_of = CK.build(chunker, docs)
    vi = R.VectorIndex(idx_texts)
    bm = R.BM25(idx_texts)
    return idx_texts, docs_of, vi, bm


def retrieve(vi, bm, query, k, mode):
    if mode == "vector":
        return vi.search(query, k)
    if mode == "bm25":
        return bm.search(query, k)
    v = vi.search(query, 12)
    b = bm.search(query, 12)
    return R.rrf([v, b])[:k]


def build_context(hits, texts, docs_of):
    lines = []
    for i, (idx, _) in enumerate(hits, 1):
        src = docs_of[idx]
        body = " ".join(texts[idx].split())[:600]
        lines.append(f"[{i}] ({src}) {body}")
    return "\n\n".join(lines)


def looks_like_refusal(answer):
    marks = ["无法回答", "没有答案", "资料中没有", "无法确定", "未提及", "资料里没有"]
    return any(m in answer for m in marks)


def count_citations(answer):
    import re

    return len(set(re.findall(r"\[(\d+)\]", answer)))


def run(k=3, chunker="recursive", mode="hybrid", tag="baseline"):
    texts, docs_of, vi, bm = build_index(chunker, mode)
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    enc_name = os.getenv("EMBED_BACKEND", "hash")
    fingerprint = {
        "prompt_version": PROMPT_VERSION,
        "encoder": enc_name,
        "chunker": chunker,
        "retrieval_mode": mode,
        "top_k": k,
        "corpus_chunks": len(texts),
        "model": os.getenv("LLM_MODEL", "deepseek-chat"),
        "temperature": 0.0,
    }

    print("=" * 96)
    print("RAG 端到端 baseline")
    print(f"配置：{json.dumps(fingerprint, ensure_ascii=False)}")
    print("=" * 96)

    rows, raw = [], []

    # ---------- 正例：应该有答案 ----------
    for q in questions:
        t0 = time.perf_counter()
        hits = retrieve(vi, bm, q["question"], k, mode)
        context = build_context(hits, texts, docs_of)
        prompt = USER_TMPL.format(context=context, question=q["question"])

        resp = chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        answer = text_of(resp)
        elapsed = time.perf_counter() - t0

        pt = getattr(common.LAST_USAGE, "prompt_tokens", 0) or 0
        ct = getattr(common.LAST_USAGE, "completion_tokens", 0) or 0
        cost = cost_of(common.LAST_USAGE)

        # 检索侧：锚点是否出现在召回的原文里
        anchor_hit = all(a in context for a in q["must_contain"])
        # 生成侧：锚点是否出现在答案里（粗粒度正确性）
        answer_hit = all(a in answer for a in q["must_contain"])

        rows.append({
            "id": q["id"],
            "question": q["question"],
            "retrieved": "检索命中" if anchor_hit else "检索缺失",
            "answer_ok": "通过" if answer_hit else "未覆盖",
            "citations": count_citations(answer),
            "refused": "是" if looks_like_refusal(answer) else "否",
            "elapsed": round(elapsed, 2),
            "tokens_in": pt,
            "tokens_out": ct,
            "cost": round(cost, 6),
        })
        raw.append({"type": "positive", "meta": q, "context": context, "answer": answer,
                    "anchor_hit": anchor_hit, "answer_hit": answer_hit,
                    "prompt_tokens": pt, "completion_tokens": ct})

        mark = "OK " if answer_hit else "!! "
        print(f"  {mark}{q['id']}  ⏱{elapsed:4.1f}s  引用{count_citations(answer)}处  "
              f"{pt}+{ct}tok  {q['question'][:34]}")

    # ---------- 负例：应该拒答 ----------
    print("\n  拒答测试（语料里没有答案的问题）：")
    for nid, question in NEGATIVE:
        hits = retrieve(vi, bm, question, k, mode)
        context = build_context(hits, texts, docs_of)
        prompt = USER_TMPL.format(context=context, question=question)

        resp = chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        answer = text_of(resp)
        pt = getattr(common.LAST_USAGE, "prompt_tokens", 0) or 0
        ct = getattr(common.LAST_USAGE, "completion_tokens", 0) or 0
        refused = looks_like_refusal(answer)

        rows.append({
            "id": nid,
            "question": question,
            "retrieved": "-",
            "answer_ok": "拒答正确" if refused else "编造风险",
            "citations": count_citations(answer),
            "refused": "是" if refused else "否",
            "elapsed": 0,
            "tokens_in": pt,
            "tokens_out": ct,
            "cost": round(cost_of(common.LAST_USAGE), 6),
        })
        raw.append({"type": "negative", "meta": {"id": nid, "question": question},
                    "context": context, "answer": answer, "refused": refused})
        print(f"    {'OK ' if refused else '!! '}{nid}  {'拒答' if refused else '没拒答'}：{answer[:40]}")

    # ---------- 汇总 ----------
    pos = [r for r in rows if r["id"].startswith("q")]
    neg = [r for r in rows if r["id"].startswith("n")]

    summary = {
        "检索命中率": f"{sum(1 for r in pos if r['retrieved'] == '检索命中')}/{len(pos)}",
        "答案覆盖锚点": f"{sum(1 for r in pos if r['answer_ok'] == '通过')}/{len(pos)}",
        "带引用比例": f"{sum(1 for r in pos if r['citations'] > 0)}/{len(pos)}",
        "拒答正确": f"{sum(1 for r in neg if r['refused'] == '是')}/{len(neg)}",
        "平均延迟": f"{sum(r['elapsed'] for r in pos) / len(pos):.2f}s",
        "总 token": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
        "总成本": f"${sum(r['cost'] for r in rows):.4f}",
    }

    print("\n" + "-" * 96)
    for k2, v in summary.items():
        print(f"  {k2:<12} {v}")
    print("-" * 96)

    out_md = OUT_DIR / f"baseline_{tag}.md"
    out_json = OUT_DIR / f"baseline_{tag}.json"
    write_md(out_md, fingerprint, rows, summary, tag)
    out_json.write_text(json.dumps({"fingerprint": fingerprint, "summary": summary, "records": raw},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_md.name} 和 {out_json.name}")
    return summary


def write_md(out_md, fp, rows, summary, tag):
    order = ["id", "question", "retrieved", "answer_ok", "citations", "refused", "elapsed", "tokens_in", "tokens_out", "cost"]
    head = ["#", "问题", "检索", "答案", "引用", "拒答", "耗时s", "输入tok", "输出tok", "成本$"]

    lines = [
        f"# RAG baseline（{tag}）",
        "",
        "## 配置指纹",
        "",
        "> 没有这一节，三个月后你无法复现这张表。",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    for k, v in fp.items():
        lines.append(f"| {k} | {v} |")

    lines += ["", "## 逐题结果", "", "| " + " | ".join(head) + " |",
              "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        q = r["question"][:26] + ("…" if len(r["question"]) > 26 else "")
        lines.append(
            f"| {r['id']} | {q} | {r['retrieved']} | {r['answer_ok']} | {r['citations']} | "
            f"{r['refused']} | {r['elapsed']} | {r['tokens_in']} | {r['tokens_out']} | {r['cost']} |"
        )

    lines += ["", "## 汇总", "", "| 指标 | 值 |", "|---|---|"]
    for k, v in summary.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## 怎么用这张表",
        "",
        "以后每改一个东西（分块 / embedding / k / prompt），重跑一次并存成新文件对比：",
        "",
        "```powershell",
        ".\\\\.venv\\\\Scripts\\\\python.exe rag_e2e.py --chunker structured --k 5",
        "```",
        "",
        "对比时看四列就够：",
        "",
        "- **检索**：召回的时候，正确答案在不在资料里（不在就别怪模型）",
        "- **答案**：锚点有没有出现在回答里（生成侧有没有丢信息）",
        "- **引用**：有没有标 [编号]（没有引用 = 无法溯源 = 不可用）",
        "- **拒答**：问到语料外的内容时会不会编（编 = 最严重的问题）",
        "",
        "> 顺序很重要：**先看检索，再看答案**。检索缺失时模型再强也答不对；",
        "> 检索命中但答案丢了，才是 prompt 的问题。",
    ]

    out_md.write_text("\n".join(lines), encoding="utf-8")


def collect_summary():
    """把所有 baseline_*.json 汇总成一张对比表。"""
    import glob

    files = sorted(glob.glob(str(OUT_DIR / "baseline_*.json")))
    if not files:
        print("还没有 baseline 数据，先跑 rag_e2e.py")
        return

    rows = []
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        fp, sm = d["fingerprint"], d["summary"]
        rows.append({
            "配置": f"{fp['chunker']} / {fp['retrieval_mode']} / k={fp['top_k']}",
            "检索命中": sm["检索命中率"],
            "答案覆盖": sm["答案覆盖锚点"],
            "带引用": sm["带引用比例"],
            "拒答": sm["拒答正确"],
            "延迟": sm["平均延迟"],
            "成本": sm["总成本"],
        })

    cols = ["配置", "检索命中", "答案覆盖", "带引用", "拒答", "延迟", "成本"]
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) + 2 for c in cols}
    print("=" * 84)
    print("RAG baseline 对比表（同一套 8 + 2 题）")
    print("=" * 84)
    print("".join(c.ljust(widths[c]) for c in cols))
    print("-" * 84)
    for r in rows:
        print("".join(str(r[c]).ljust(widths[c]) for c in cols))
    print("-" * 84)
    print("""
读法：
  · 「检索命中」和「答案覆盖」应该高度相关 —— 检索不对，答案不可能对。
  · 如果检索命中高但答案覆盖低，问题在 prompt（模型没把资料用起来）。
  · 「拒答」不是越高越好：拒掉了本该回答的题，说明检索或指令太保守。""")
    return rows


def main():
    args = sys.argv[1:]

    if "--summary" in args:
        collect_summary()
        return
    k, chunker, mode = 3, "recursive", "hybrid"
    for i, a in enumerate(args):
        if a == "--k" and i + 1 < len(args):
            k = int(args[i + 1])
        elif a == "--chunker" and i + 1 < len(args):
            chunker = args[i + 1]
        elif a == "--mode" and i + 1 < len(args):
            mode = args[i + 1]

    tag = f"k{k}-{chunker}-{mode}-{os.getenv('EMBED_BACKEND', 'hash')}"
    run(k=k, chunker=chunker, mode=mode, tag=tag)


if __name__ == "__main__":
    main()