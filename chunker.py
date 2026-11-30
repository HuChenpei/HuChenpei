"""chunker.py —— Day 17：三种分块策略 + 四列对比

跑法：
    .\\.venv\\Scripts\\python.exe chunker.py              # 四列对比表
    .\\.venv\\Scripts\\python.exe chunker.py --show recursive   # 肉眼看某策略切出来的块
    .\\.venv\\Scripts\\python.exe chunker.py --show parent_child

三种策略：
    1. structured   —— 按 Markdown 标题切 + 面包屑前缀 + 原子块保护（代码块/表格不切）
    2. recursive    —— 按分隔符逐级降级（\\n\\n → \\n → 。 → … → 字），不依赖标题
    3. parent_child —— 父块 800 字做上下文，子块 150 字做索引；检索子块、返回父块

为什么要三种而不是一种：
    语料是混合的 —— 有标题的 markdown、没标题的 docx、有表格有代码。
    任何一种单一策略都会在某类文档上翻车，所以要量化对比。

对比四个指标：
    recall@3       找不找得到（评测集 8 条）
    句子完整率      块是否结束在句号/表格/代码围栏边界上
    碎片率          长度 < 100 字的块占比
    返回平均字数    真正喂给模型的字数（父子块会明显变大）
"""

import json
import re
import sys
from pathlib import Path

import s03_rag as R

BASE = Path(__file__).resolve().parent
CORPUS = BASE / "data" / "rag" / "corpus"
QUESTIONS = BASE / "data" / "rag" / "questions.jsonl"

FRAGMENT_LEN = 100
GOOD_END = set("。！？；：!?;:」』）】》\"'`")


# ================================================================ 工具
def load_corpus():
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(CORPUS.glob("*.txt"))]


def ends_well(text: str) -> bool:
    """块是否结束在一个"干净"的边界上。"""
    t = text.rstrip()
    if not t:
        return False
    if t.endswith("```") or t.endswith("|"):
        return True
    return t[-1] in GOOD_END


def protect_atoms(text: str):
    """把代码块、表格整体挖出来，用占位符替换。

    ⚠️ 这是三个策略共用的关键一步：
        任何"有内部结构"的对象，都不能被普通切分规则处理。
        占位符很短，所以切分器永远不会在它内部下刀；切完再原样还原。
    """
    blocks = []

    def stash(m):
        blocks.append(m.group(0).rstrip("\n"))
        return f"⟦B{len(blocks) - 1}⟧"

    # 围栏代码块
    text = re.sub(r"```[^\n]*\n.*?```", stash, text, flags=re.S)
    # 连续以 | 开头的行 = Markdown 表格
    text = re.sub(r"(?:^\|.*(?:\n|$))+", stash, text, flags=re.M)
    return text, blocks


def restore_atoms(text: str, blocks) -> str:
    for i, b in enumerate(blocks):
        text = text.replace(f"⟦B{i}⟧", b)
    return text


# ================================================================ 策略 1：结构切分
def chunk_structured(text: str, max_len: int = 400):
    """按标题切，块前加面包屑；代码块/表格整体保护。"""
    guarded, blocks = protect_atoms(text)
    chunks = R.chunk_by_heading(guarded, max_len=max_len)
    return [restore_atoms(c, blocks).strip() for c in chunks if c.strip()]


# ================================================================ 策略 2：递归切分
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def chunk_recursive(text: str, size: int = 400):
    """按分隔符优先级逐级降级，直到每块都 <= size。"""
    guarded, blocks = protect_atoms(text)

    def _split(t: str, seps):
        if len(t) <= size:
            return [t]
        if not seps:
            # 连字符都切不开了，只能硬切
            return [t[i : i + size] for i in range(0, len(t), size)]

        sep = seps[0]
        if sep == "":
            parts = list(t)
            pieces = parts
        else:
            parts = t.split(sep)
            pieces = [p + sep for p in parts[:-1]] + [parts[-1]]

        out, buf = [], ""
        for piece in pieces:
            if len(piece) > size:
                if buf:
                    out.append(buf)
                    buf = ""
                out.extend(_split(piece, seps[1:]))
            elif len(buf) + len(piece) <= size:
                buf += piece
            else:
                out.append(buf)
                buf = piece
        if buf:
            out.append(buf)
        return out

    raw = _split(guarded, SEPARATORS)
    return [restore_atoms(c, blocks).strip() for c in raw if c.strip()]


# ================================================================ 策略 3：父子块
def chunk_parent_child(text: str, p_size: int = 800, c_size: int = 150):
    """返回 (父块列表, [(子块文本, 父块下标), ...])。

    子块用于建索引，父块用于喂模型。
    子块按句子切（尽量），父块按递归切。
    """
    parents = chunk_recursive(text, size=p_size)
    children = []

    def split_sentences(t):
        parts = re.split(r"(?<=[。！？\n])", t)
        return [p for p in parts if p.strip()]

    for pi, p in enumerate(parents):
        buf = ""
        for s in split_sentences(p):
            if len(buf) + len(s) <= c_size:
                buf += s
            else:
                if buf.strip():
                    children.append((buf.strip(), pi))
                buf = s if len(s) <= c_size else ""
                if not buf:                       # 单句超长，硬切
                    for i in range(0, len(s), c_size):
                        piece = s[i : i + c_size].strip()
                        if piece:
                            children.append((piece, pi))
        if buf.strip():
            children.append((buf.strip(), pi))

    return parents, children


# ================================================================ 统一的切块入口
def build(strategy: str, docs):
    """返回 (索引单元列表, 返回文本列表, 出处列表)。

    索引单元 = 参与检索的块；返回文本 = 真正拼进 prompt 的文本。
    对普通策略两者相同；对父子块，索引是子块、返回是父块。
    """
    idx_texts, ret_texts, docs_of = [], [], []

    for name, text in docs:
        if strategy == "structured":
            cs = chunk_structured(text)
            idx_texts += cs
            ret_texts += cs
            docs_of += [name] * len(cs)

        elif strategy == "recursive":
            cs = chunk_recursive(text)
            idx_texts += cs
            ret_texts += cs
            docs_of += [name] * len(cs)

        elif strategy == "parent_child":
            parents, children = chunk_parent_child(text)
            idx_texts += [c for c, _ in children]
            ret_texts += [parents[pi] for _, pi in children]   # 子块 → 父块
            docs_of += [name] * len(children)

        else:
            raise SystemExit(f"未知策略 {strategy}")

    return idx_texts, ret_texts, docs_of


# ================================================================ 指标
def evaluate(strategy: str, docs, questions, k=3, mode="hybrid"):
    idx_texts, ret_texts, docs_of = build(strategy, docs)

    vi = R.VectorIndex(idx_texts)
    bm = R.BM25(idx_texts)

    total, perfect, returned_lens = 0.0, 0, []
    seen_parents = 0

    for q in questions:
        if mode == "vector":
            hits = vi.search(q["question"], k)
        elif mode == "bm25":
            hits = bm.search(q["question"], k)
        else:
            v = vi.search(q["question"], 12)
            b = bm.search(q["question"], 12)
            hits = [(i, s) for i, s in R.rrf([v, b])[:k]]

        # 父子块：同父去重（只保留第一次出现的父块文本）
        picked, seen = [], set()
        for i, _ in hits:
            key = id(ret_texts[i])
            if strategy == "parent_child" and key in seen:
                continue
            seen.add(key)
            picked.append(i)

        joined = "\n".join(ret_texts[i] for i in picked)
        miss = [a for a in q["must_contain"] if a not in joined]
        recall = 1 - len(miss) / len(q["must_contain"])
        total += recall
        if not miss:
            perfect += 1

        returned_lens.append(sum(len(ret_texts[i]) for i in picked))

    n = len(questions)
    frag = sum(1 for t in idx_texts if len(t) < FRAGMENT_LEN)
    good = sum(1 for t in idx_texts if ends_well(t))

    return {
        "策略": strategy,
        "索引块数": len(idx_texts),
        "recall@3": f"{total / n:.0%}",
        "_recall": total / n,
        "全中": f"{perfect}/{n}",
        "句子完整率": f"{good / len(idx_texts):.0%}",
        "碎片率": f"{frag / len(idx_texts):.0%}",
        "返回平均字数": f"{sum(returned_lens) / n:.0f}",
    }


# ================================================================ 入口
def show(strategy: str, docs, limit=6):
    idx_texts, ret_texts, docs_of = build(strategy, docs)
    print(f"\n策略 {strategy}：索引 {len(idx_texts)} 块，返回 {len(ret_texts)} 段")
    for i, t in enumerate(idx_texts[:limit]):
        head = " ".join(t.split())[:70]
        print(f"\n  #{i} ({len(t)} 字, 完整={'Y' if ends_well(t) else 'N'}) "
              f"[{docs_of[i]}]")
        print(f"     头：{head}")
        print(f"     尾：{' '.join(t.split())[-50:]}")

    if strategy == "parent_child":
        print("\n  —— 子块命中后实际返回的父块（会明显更长）：")
        for i, t in enumerate(ret_texts[:2]):
            print(f"    #{i} 子块 {len(idx_texts[i])} 字 → 父块 {len(t)} 字")


def main():
    args = sys.argv[1:]
    docs = load_corpus()
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    if "--show" in args:
        idx = args.index("--show")
        strategy = args[idx + 1] if idx + 1 < len(args) else "recursive"
        show(strategy, docs)
        return

    print("=" * 88)
    print(f"分块策略对比（{len(docs)} 个文件，{len(questions)} 条评测问题，检索用 hybrid）")
    print("=" * 88)

    rows = []
    for s in ("structured", "recursive", "parent_child"):
        rows.append(evaluate(s, docs, questions))

    cols = ["策略", "索引块数", "recall@3", "全中", "句子完整率", "碎片率", "返回平均字数"]
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) + 2 for c in cols}
    print("".join(c.ljust(widths[c]) for c in cols))
    print("-" * 88)
    for r in rows:
        print("".join(str(r[c]).ljust(widths[c]) for c in cols))

    best = max(rows, key=lambda r: r["_recall"])
    print("-" * 88)
    print(f"最好的是 {best['策略']}（recall {best['recall@3']}）")
    print("""
怎么读这张表：
  · recall@3 高 = 找得对；句子完整率高 = 块边界干净；碎片率低 = 没有一堆没用的短块
  · 返回平均字数 是真正喂给模型的量：父子块会明显变大，那是"上下文更全"的代价
  · 任何一个指标都不该孤立看：recall 高但返回 2000 字/次，成本也上去了

肉眼看切出来的块：
    .\\.venv\\Scripts\\python.exe chunker.py --show structured
    .\\.venv\\Scripts\\python.exe chunker.py --show recursive
    .\\.venv\\Scripts\\python.exe chunker.py --show parent_child""")


if __name__ == "__main__":
    main()