"""embed_build.py —— Day 18：批量向量化脚本

跑法：
    # 1. 自检编码器（维度、模长、语义相似度是否真的出现）
    .\\.venv\\Scripts\\python.exe encoder.py

    # 2. 全量向量化（默认哈希基线，秒级）
    .\\.venv\\Scripts\\python.exe embed_build.py

    # 3. 换成真模型（需要先 pip install fastembed）
    $env:EMBED_BACKEND="fastembed"
    .\\.venv\\Scripts\\python.exe embed_build.py --force

    # 4. 只看账：不同模型的维度/耗时/成本对比
    .\\.venv\\Scripts\\python.exe embed_build.py --bench

这个脚本要搞清楚三件事（任务原文）：
    维度   —— 512 / 768 / 1024 / 1536 是什么区别
    归一化 —— 为什么必须做，不做会怎样
    成本   —— 78,637 字语料，各模型各花多少钱

产出：
    data/rag/index/<backend>_<strategy>/vecs.npy   向量矩阵 (n, dim)
    data/rag/index/<backend>_<strategy>/meta.json   块文本 / 出处 / 父块
"""

import json
import os
import sys
import time
from pathlib import Path

import chunker as CK
from encoder import get_encoder

BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "data" / "rag" / "index"


def build_vectors(strategy="recursive", force=False):
    if not CK.CORPUS.exists():
        sys.exit(f"找不到语料 {CK.CORPUS}，先跑 docparse.py")

    enc = get_encoder()
    out_dir = INDEX_DIR / f"{enc.name.replace('/', '_')}_{strategy}"
    vec_path = out_dir / "vecs.npy"
    meta_path = out_dir / "meta.json"

    docs = CK.load_corpus()
    idx_texts, ret_texts, docs_of = CK.build(strategy, docs)

    if vec_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[跳过] 已有索引：{out_dir}")
        print(f"       {meta['n_chunks']} 块 · {meta['dim']} 维 · "
              f"建/{meta['encoder']} · 生成于 {meta['built_at']}")
        print("       要重建加 --force")
        return out_dir, meta

    # 估 token：中文约 0.7 token/字，英文约 0.25 token/字符
    n_chars = sum(len(t) for t in idx_texts)
    est_tokens = int(n_chars * 0.7)

    print(f"编码器 {enc.name}（{enc.dim} 维）")
    print(f"  块数 {len(idx_texts):,} · 总字数 {n_chars:,} · 估算 {est_tokens:,} tokens")

    t0 = time.time()
    vecs = enc.encode(idx_texts, batch_size=32)
    elapsed = time.time() - t0

    import numpy as np

    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, mat)

    meta = {
        "encoder": enc.name,
        "dim": int(mat.shape[1]),
        "strategy": strategy,
        "n_chunks": len(idx_texts),
        "n_chars": n_chars,
        "est_tokens": est_tokens,
        "elapsed_sec": round(elapsed, 3),
        "norm_min": round(float(norms.min()), 6),
        "norm_max": round(float(norms.max()), 6),
        "cost_usd": round(enc.cost(est_tokens), 6),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        # 返回文本单独存：父子块时它是父块，长度远大于块
        "chunks": idx_texts,
        "returned": ret_texts,
        "docs": docs_of,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    print(f"\n已写入 {out_dir}")
    print(f"  形状 {mat.shape} · 耗时 {elapsed:.2f}s · "
          f"{len(idx_texts) / max(elapsed, 1e-9):.0f} 块/秒")
    print(f"  模长范围 [{norms.min():.4f}, {norms.max():.4f}]（应≈1.0，归一化了）")
    print(f"  估算成本 ${meta['cost_usd']:.6f}"
          + ("（本地模型，0 元）" if enc.price_per_1k == 0 else ""))
    return out_dir, meta


def bench():
    """对比不同编码器：维度、耗时、以及"语义相似度"是否真的出现。"""
    print("=" * 80)
    print("编码器对比（同一批 20 个块 + 4 组相似度探针）")
    print("=" * 80)

    docs = CK.load_corpus()
    texts, _, _ = CK.build("recursive", docs)
    sample = texts[:20]

    probes = [("滑窗裁剪", "摘要压缩"), ("学分", "总学分"),
              ("RAG", "检索增强生成"), ("工具调用", "function calling")]

    rows = []
    for backend in ("hash", "fastembed", "api"):
        try:
            enc = get_encoder(backend)
        except SystemExit as e:
            print(f"\n[{backend}] 跳过：{str(e).splitlines()[0]}")
            continue

        t0 = time.time()
        enc.encode(sample)
        dt = time.time() - t0

        pv = enc.encode([a for a, _ in probes] + [b for _, b in probes])
        n = len(probes)
        sims = [sum(x * y for x, y in zip(pv[i], pv[n + i])) for i in range(n)]

        rows.append((backend, enc.name, enc.dim, dt, sims))

    print(f"\n{'后端':<10} {'模型':<28} {'维度':>6} {'20块耗时':>9}")
    print("-" * 80)
    for backend, name, dim, dt, _ in rows:
        print(f"{backend:<10} {name:<28} {dim:>6} {dt:>8.2f}s")

    print("\n语义相似度探针（越接近 1 说明越懂语义）：")
    print(f"  {'配对':<28} " + "".join(f"{b:>12}" for b, *_ in rows))
    for i, (a, b) in enumerate(probes):
        line = f"  {a + ' vs ' + b:<28} "
        line += "".join(f"{sims[i]:>12.3f}" for *_, sims in rows)
        print(line)

    print("""
怎么读：
  · hash 那一列会接近 0（字面不同就判无关），这证明它没有语义。
  · fastembed/api 列应该明显更高 —— 这才是"换 embedding 的收益"，可量化。
  · 维度不是越大越好：512 维够用的场景，1536 维只是多花存储和计算。""")


def main():
    args = sys.argv[1:]
    if "--bench" in args:
        bench()
        return

    strategy = "recursive"
    if "--strategy" in args:
        strategy = args[args.index("--strategy") + 1]

    build_vectors(strategy=strategy, force="--force" in args)


if __name__ == "__main__":
    main()