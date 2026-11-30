"""docparse.py —— Day 16：文档解析与清洗（RAG 的第 ① 环节）

跑法：
    .\\.venv\\Scripts\\python.exe docparse.py

输入：data/rag/raw/  （.md / .docx / .pdf 混合）
输出：data/rag/corpus/*.txt   +   data/rag/parse_report.md

为什么这一天单独拎出来做：
    RAG 的上限由「喂进去的文本」决定。解析没做好，后面的分块、向量化、
    rerank 全都在处理垃圾。这一环没有模型参与，全是工程活 —— 也最容易被跳过。

三种格式，三条完全不同的路：

    .md    直接读，保留代码块与标题层级（无损）
    .docx  按「块」遍历，段落和表格能分开处理（半结构化）
    .pdf   只能拿到文本流，结构全丢（有损）—— 页眉页脚会混进正文

三件事必须特殊处理：
    ① 代码块：清洗时一律跳过，否则代码会被改坏
    ② 表格：docx 能转成 Markdown 表；pdf 的表格基本必散，只能标记警告
    ③ 页眉页脚：pdf 靠「跨页重复行」统计删除；docx 的页眉在 section 里，不混正文
"""

import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "rag" / "raw"
OUT_DIR = BASE_DIR / "data" / "rag" / "corpus"
REPORT = BASE_DIR / "data" / "rag" / "parse_report.md"

# ---------------------------------------------------------------- 清洗规则

# 常见乱码：来源通常是「UTF-8 后被按 GBK 解读」或 PDF 字体嵌入问题
MOJIBAKE = {
    "锟斤拷": "",          # 典型 GBK/UTF-8 反复转换垃圾
    "ï¿½": "",             # UTF-8 的 U+FFFD 被当 Latin-1
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "—",
    "â€”": "—",
    "\u200b": "",          # 零宽空格
    "\ufeff": "",          # BOM
    "\xa0": " ",           # 不换行空格
    "\u3000": " ",         # 全角空格
}

# 纯页码行：7 / - 7 - / 第 7 页 / Page 7 of 20
PAGE_NO = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:\d{1,4}|第\s*\d{1,4}\s*页(?:\s*[/／]\s*共?\s*\d{1,4}\s*页)?"
    r"|Page\s*\d{1,4}(?:\s*of\s*\d{1,4})?|P\.?\s*\d{1,4})\s*(?:[-–—])?\s*$",
    re.I,
)

CODE_FENCE = re.compile(r"(^```.*?^```[ \t]*$)", re.S | re.M)

# 康熙部首 / CJK 兼容汉字：字形一样，码位不同。
#   实测来源：中文 PDF 的字体把「生」映射成 U+2F63（KANGXI RADICAL LIFE）。
#   后果：人看着没错，但检索（关键词/BM25）100% 失配，向量也会偏。
#   修法：只对这几段码位做 NFKC 归一，不动正文的中文标点（全角逗号要留着）。
VARIANT_RANGES = (
    (0x2E80, 0x2EFF),   # CJK Radicals Supplement
    (0x2F00, 0x2FDF),   # Kangxi Radicals
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
)


def fix_cjk_variants(text: str) -> tuple[str, int]:
    """把康熙部首/兼容汉字换成标准汉字。返回 (新文本, 修了几个字符)。"""
    out, changed = [], 0
    for ch in text:
        cp = ord(ch)
        if any(lo <= cp <= hi for lo, hi in VARIANT_RANGES):
            fixed = unicodedata.normalize("NFKC", ch)
            if fixed != ch:
                changed += 1
                out.append(fixed)
                continue
        out.append(ch)
    return "".join(out), changed


def clean_text(text: str, filename: str = "") -> tuple[str, dict]:
    """通用清洗。返回 (清洗后文本, 统计)。

    顺序很重要：先保护代码块 → 再做所有替换 → 最后还原。
    """
    stat = {"in_lines": len(text.splitlines()), "in_chars": len(text), "dropped_lines": 0}

    # ① 把围栏代码块挖出来，用占位符替换，避免被清洗规则误伤
    blocks = []

    def stash(m):
        blocks.append(m.group(1))
        return f"\x00CODE{len(blocks) - 1}\x00"

    text = CODE_FENCE.sub(stash, text)

    # ② 乱码与不可见字符
    for bad, good in MOJIBAKE.items():
        text = text.replace(bad, good)

    # ②' 字形变体（康熙部首等）—— 这一步不做，PDF 里的「⽣」永远搜不到「生」
    text, stat["variant_fixed"] = fix_cjk_variants(text)

    # ③ 行级处理：去行尾空白、丢纯页码行、丢空行挤压
    kept = []
    for line in text.splitlines():
        line = line.rstrip()
        if PAGE_NO.match(line):
            stat["dropped_lines"] += 1
            continue
        kept.append(line)

    # ④ 多个空行压成一个
    out, blank = [], 0
    for line in kept:
        if line.strip():
            blank = 0
            out.append(line)
        else:
            blank += 1
            if blank <= 1:
                out.append("")
    text = "\n".join(out).strip() + "\n"

    # ⑤ 还原代码块
    for i, blk in enumerate(blocks):
        text = text.replace(f"\x00CODE{i}\x00", blk)

    stat["out_lines"] = len(text.splitlines())
    stat["out_chars"] = len(text)
    return text, stat


# ---------------------------------------------------------------- Markdown
def parse_markdown(path: Path) -> tuple[str, dict]:
    """Markdown 无损：直接读，什么都不用做。

    唯一的讲究是编码：用 utf-8-sig 读，顺手吃掉 BOM。
    """
    return path.read_text(encoding="utf-8-sig"), {"tables": 0}


# ---------------------------------------------------------------- Word
def _iter_docx_blocks(doc):
    """按**正文顺序**遍历段落和表格。

    ⚠️ 这是 docx 解析最容易被忽略的一点：
        doc.paragraphs 和 doc.tables 是两个独立列表，
        分别遍历会丢掉它们的相对位置 —— 表格会全部跑到文末。
    """
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from docx.oxml.ns import qn

    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def _table_to_markdown(table) -> str:
    """把 Word 表格转成 Markdown 管道表。

    为什么不用纯文本：表格一旦被拉平成"一行一个单元格"，
    模型就分不清哪是表头、哪一行对应哪一列 —— 这是 RAG 里最常见的
    "检索到了但答错"的原因之一。
    """
    rows = []
    for row in table.rows:
        cells = [c.text.strip().replace("\n", " ").replace("|", "\\|") for c in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    lines = ["| " + " | ".join(rows[0]) + " |",
             "|" + "|".join(["---"] * width) + "|"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def parse_docx(path: Path) -> tuple[str, dict]:
    from docx import Document

    doc = Document(str(path))
    parts, n_tables = [], 0

    for block in _iter_docx_blocks(doc):
        if block.__class__.__name__ == "Table":
            md = _table_to_markdown(block)
            if md:
                parts.append(md)
                n_tables += 1
        else:
            text = block.text.strip()
            if not text:
                continue
            style = (block.style.name or "").lower()
            # 标题层级要保留：分块时「按标题切」就靠这个 # 号
            if style.startswith("heading") or "标题" in style:
                level = "".join(ch for ch in style if ch.isdigit()) or "1"
                parts.append("#" * min(int(level), 6) + " " + text)
            else:
                parts.append(text)

    return "\n\n".join(parts), {"tables": n_tables}


# ---------------------------------------------------------------- PDF
REPEAT_RATIO = 0.5   # 出现在 ≥50% 页面上的行，判定为页眉/页脚
MIN_PAGES_FOR_REPEAT = 3   # 少于 3 页时不要做「重复行」判断


def parse_pdf(path: Path) -> tuple[str, dict]:
    """PDF 只能拿到文本流，结构全丢。

    页眉页脚的处理办法：统计「每页都出现的行」。真正的内容不会每页重复，
    而页眉（书名/章节名）和页脚（页码）会 —— 按这个特征删掉。

    ⚠️ 页数少的时候这个办法不可靠：
        2 页的文档，任何在两页都出现的句子都会被当成页眉删掉。
        所以加了个门槛（MIN_PAGES_FOR_REPEAT）—— 这是真实 RAG 工程里
        必须做的「启发式兜底」，否则会把正文删没。
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages.append([l.strip() for l in txt.splitlines()])

    if not pages:
        return "", {"pages": 0, "tables": 0, "dropped_repeat": 0}

    repeated, note = set(), ""
    if len(pages) >= MIN_PAGES_FOR_REPEAT:
        counter = Counter()
        for lines in pages:
            for line in set(lines):
                if 2 <= len(line) <= 40:
                    counter[line] += 1

        threshold = max(2, int(len(pages) * REPEAT_RATIO))
        repeated = {line for line, n in counter.items() if n >= threshold}
    else:
        note = f"仅 {len(pages)} 页，跳过页眉页脚统计（阈值不可靠）"

    out, dropped = [], 0
    for lines in pages:
        for line in lines:
            if line in repeated:
                dropped += 1
                continue
            out.append(line)
        out.append("")      # 页间空行

    text = "\n".join(out)
    # PDF 里英文断词很常见：行尾 "-" + 换行 → 合成一个词
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    info = {"pages": len(pages), "tables": 0, "dropped_repeat": dropped,
            "repeated_lines": sorted(repeated)[:5]}
    if note:
        info["note"] = note
    return text, info


# ---------------------------------------------------------------- 主流程
def main():
    if not RAW_DIR.exists():
        sys.exit(f"没有找到 {RAW_DIR}，先把原始文件放进去")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = [
        "# 解析报告\n",
        "| 文件 | 格式 | 原字符 | 清洗后 | 原行 | 后行 | 表格 | 字形修复 | 删行 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    files = sorted([p for p in RAW_DIR.iterdir() if p.suffix.lower() in (".md", ".docx", ".pdf")])
    total_in = total_out = 0
    warnings = []

    for path in files:
        suffix = path.suffix.lower()
        note = ""
        try:
            if suffix == ".md":
                raw, meta = parse_markdown(path)
            elif suffix == ".docx":
                raw, meta = parse_docx(path)
            elif suffix == ".pdf":
                raw, meta = parse_pdf(path)
            else:
                continue
        except Exception as e:  # noqa: BLE001
            warnings.append(f"- ❌ `{path.name}` 解析失败：{type(e).__name__}: {e}")
            continue

        cleaned, stat = clean_text(raw, path.name)
        out_path = OUT_DIR / (path.stem + ".txt")
        out_path.write_text(cleaned, encoding="utf-8")

        total_in += stat["in_chars"]
        total_out += stat["out_chars"]

        dropped = meta.get("dropped_repeat", 0) + stat["dropped_lines"]
        report.append(
            f"| {path.name} | {suffix[1:]} | {stat['in_chars']:,} | {stat['out_chars']:,} "
            f"| {stat['in_lines']} | {stat['out_lines']} | {meta.get('tables', 0)} "
            f"| {stat.get('variant_fixed', 0)} | {dropped} |"
        )
        print(f"[OK] {path.name:46s} {stat['in_chars']:>7,} → {stat['out_chars']:>7,} 字符"
              f"  表格 {meta.get('tables', 0)}  字形修复 {stat.get('variant_fixed', 0)}"
              f"  删行 {dropped}")

    report.append("")
    report.append(f"**合计**：{len(files)} 个文件，{total_in:,} → {total_out:,} 字符"
                  f"（清洗掉 {total_in - total_out:,}，{100 * (total_in - total_out) / max(total_in, 1):.1f}%）")
    if warnings:
        report.append("\n## 警告")
        report.extend(warnings)

    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n语料已写入 {OUT_DIR}")
    print(f"报告：{REPORT}")


if __name__ == "__main__":
    main()