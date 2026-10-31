"""s04 —— 阶段四：评测。没有这一步，你简历上没有任何数字可写。

对应计划表：W4（2026-11-23 ~ 11-29）

跑法：
    python s04_eval.py

它会跑「四组配置 × 10 条问题」，打印一张对比表。
这张表就是你简历上「recall@3 从 0.62 提升到 0.81」的来源。

评测集怎么造（面试必问）：
    不要用模型生成问题——模型生成的问题往往和原文用词高度重合，
    检索一测就命中，指标虚高，你自己都骗自己。

    正确做法（就是这里 questions.jsonl 的形式）：
      1. 你自己读文档，手写 10~50 个「真人会怎么问」的问题
      2. 每条标注一个「必须出现在正确答案里的关键词」（must_contain）
      3. 关键词必须在原文里真实存在，且唯一指向那一段

    这叫「黄金答案锚点」。它不如标注 chunk_id 精确，但对分块策略变化免疫——
    你换分块方式，评测集不用重做。这就是它能做消融实验的原因。

指标：
    recall@k —— 前 k 条里，有没有命中「包含关键词的那一块」
    MRR      —— 命中的那一块排第几（1/rank 的平均），衡量排序质量
"""

import json
import os
import sys

from s03_rag import Pipeline

EVAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval", "questions.jsonl")


def load_eval():
    items = []
    with open(EVAL_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def hit(text, must_contain):
    return all(k in text for k in must_contain)


def evaluate(pipeline, items, k=3):
    """返回 (recall@k, MRR)。"""
    hits = 0
    rr = 0.0
    misses = []

    for it in items:
        results = pipeline.retrieve(it["q"], k=k)
        rank = None
        for pos, (_, text) in enumerate(results, start=1):
            if hit(text, it["must_contain"]):
                rank = pos
                break
        if rank:
            hits += 1
            rr += 1.0 / rank
        else:
            misses.append(it["q"])

    n = len(items)
    return hits / n, rr / n, misses


CONFIGS = [
    ("① 固定分块 + 纯向量", dict(chunker="fixed", hybrid=False)),
    ("② 标题分块 + 纯向量", dict(chunker="heading", hybrid=False)),
    ("③ 标题分块 + 混合 + RRF", dict(chunker="heading", hybrid=True, use_rrf=True)),
    ("④ 标题分块 + 混合 + RRF + 重排", dict(chunker="heading", hybrid=True, use_rrf=True, use_rerank=True)),
]


def main():
    items = load_eval()
    print(f"评测集：{len(items)} 条问题\n")
    print(f"{'配置':<30}{'recall@3':>10}{'MRR':>10}{'失败数':>8}")
    print("-" * 62)

    rows = []
    for name, cfg in CONFIGS:
        p = Pipeline(**cfg)
        r, mrr, misses = evaluate(p, items, k=3)
        rows.append((name, r, mrr, misses))
        print(f"{name:<30}{r:>10.2f}{mrr:>10.2f}{len(misses):>8}")

    best = max(rows, key=lambda x: x[1])
    base = rows[0]
    print("-" * 62)
    print(f"\n最好的一组：{best[0]}")
    print(f"相对基线提升：recall@3 {base[1]:.2f} → {best[1]:.2f}")
    if best[3]:
        print(f"\n仍然失败的问题（这些才是你下一步要优化的地方）：")
        for q in best[3]:
            print(f"  - {q}")

    print("\n" + "=" * 62)
    print("TODO(必须) 三件事：")
    print("  1. 把评测集扩到 50 条。10 条测不出差异，噪声比信号大。")
    print("  2. 加一个「配置 ⑤：父子块」。这是最常见也最有效的改动。")
    print("  3. 加 faithfulness 指标：让模型判断「答案是否被检索到的原文支持」。")
    print("     做法：抽出答案里的每个结论句，逐句问模型「这句能否由资料推出」，")
    print("     统计比例为 1 的句子占比。这就是 RAGAS 的 faithfulness 简化版。")
    print()
    print("做完这三件事，你就有一份可以写进简历的《RAG 评测报告》了。")
    print("=" * 62)


if __name__ == "__main__":
    if not os.path.exists(EVAL_FILE):
        sys.exit(f"找不到评测文件：{EVAL_FILE}")
    main()
