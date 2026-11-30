"""encoder.py —— 统一的 embedding 接口（Day 18 的核心）

为什么要抽这一层：
    "用哪个 embedding" 是个可替换的决策。如果直接调 fastembed 的 API，
    想换成 API embedding 就得改一堆文件。抽成接口后，换实现只改一行环境变量。

三种实现：
    hash        —— 假向量（字符二元组 + crc32 打桶）。零依赖、零成本，用来当基线。
    fastembed   —— 本地 ONNX 模型（bge-small-zh 等）。不用 torch，CPU 也能跑。
    api         —— OpenAI 兼容的 /v1/embeddings（OpenAI / 阿里云 / 智谱 都是这个格式）。

切换方式（.env 或环境变量）：
    EMBED_BACKEND=hash | fastembed | api | auto      # auto = 能装就用本地，否则 hash
    EMBED_MODEL=BAAI/bge-small-zh-v1.5               # fastembed 用
    EMBED_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
    EMBED_API_KEY=sk-xxx
    EMBED_API_MODEL=text-embedding-v3
"""

import math
import os
import zlib

# 每 1000 token 的价格（美元），只用来算账，不影响功能
PRICES = {
    "hash": 0.0,
    "BAAI/bge-small-zh-v1.5": 0.0,       # 本地，只耗电
    "BAAI/bge-m3": 0.0,
    "text-embedding-3-small": 0.00002,
    "text-embedding-3-large": 0.00013,
    "text-embedding-v3": 0.00007,        # 阿里云，按 ¥0.0005/千 ≈ $0.00007
    "embedding-3": 0.00007,              # 智谱
}


class BaseEncoder:
    name = "base"
    dim = 0

    def encode(self, texts, batch_size=32):
        """返回 list[list[float]]，**已归一化**。

        为什么统一归一化：
            不同模型的输出模长不一样（有的 1.0，有的 12.3）。检索用的是余弦，
            归一化之后不用再算模长，而且不同模型之间的分数可比。
        """
        raise NotImplementedError

    def encode_one(self, text):
        return self.encode([text])[0]

    @property
    def price_per_1k(self):
        return PRICES.get(self.name, 0.0)

    def cost(self, n_tokens):
        return n_tokens / 1000 * self.price_per_1k


# ================================================================ 1. 哈希（基线）
class HashEncoder(BaseEncoder):
    """假向量。没有语义，只反映"字符二元组重合度"，用来当对照。"""

    def __init__(self, dim=512):
        self.name = "hash"
        self.dim = dim

    @staticmethod
    def _tokenize(text):
        t = "".join((text or "").lower().split())
        return [t[i : i + 2] for i in range(len(t) - 1)]

    def encode(self, texts, batch_size=32):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for g in self._tokenize(text):
                vec[zlib.crc32(g.encode()) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            out.append([x / norm for x in vec] if norm else vec)
        return out


# ================================================================ 2. 本地 ONNX
class FastEmbedEncoder(BaseEncoder):
    """本地模型。默认 bge-small-zh-v1.5：512 维、95MB、CPU 秒级。

    为什么选它而不是 bge-m3：
        bge-m3 是 1024 维、2.2GB、8k 上下文，效果更好但重。
        你的块只有 400 字（约 280 token），bge-small-zh 完全够用，先跑通再升级。
    """

    PREFERRED = [
        "BAAI/bge-small-zh-v1.5",     # 512 维，中文，95MB
        "BAAI/bge-m3",                # 1024 维，多语言，2.2GB
        "BAAI/bge-small-en-v1.5",     # 384 维，英文
    ]

    def __init__(self, model_name=None):
        from fastembed import TextEmbedding

        supported = {m["model"] for m in TextEmbedding.list_supported_models()}
        if model_name:
            if model_name not in supported:
                raise SystemExit(f"fastembed 不支持 {model_name!r}。可选示例：{sorted(supported)[:12]}")
            chosen = model_name
        else:
            chosen = next((m for m in self.PREFERRED if m in supported), None)
            if chosen is None:
                raise SystemExit("fastembed 里没有可用模型，请设置 EMBED_MODEL")

        self.name = chosen
        self._model = TextEmbedding(model_name=chosen)
        # 拿真实维度：编码一条空串太浪费，直接读模型配置
        info = next(m for m in TextEmbedding.list_supported_models() if m["model"] == chosen)
        self.dim = info.get("dim") or len(self.encode(["测试"])[0])

    def encode(self, texts, batch_size=32):
        vecs = [list(map(float, v)) for v in self._model.embed(list(texts), batch_size=batch_size)]
        # fastembed 一般已归一化，但不同模型不一致，统一再过一遍
        out = []
        for v in vecs:
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v] if n else v)
        return out


# ================================================================ 3. HTTP API
class ApiEncoder(BaseEncoder):
    """OpenAI 兼容的 /v1/embeddings。阿里云百炼、智谱、OpenAI 都是这个格式。"""

    def __init__(self):
        import json
        import urllib.request

        base = os.getenv("EMBED_API_BASE", "").rstrip("/")
        key = os.getenv("EMBED_API_KEY", "")
        model = os.getenv("EMBED_API_MODEL", "text-embedding-3-small")
        if not base or not key:
            raise SystemExit(
                "api 模式需要 EMBED_API_BASE 和 EMBED_API_KEY。\n"
                "  阿里云：https://dashscope.aliyuncs.com/compatible-mode/v1\n"
                "  智谱：  https://open.bigmodel.cn/api/paas/v4\n"
                "  OpenAI：https://api.openai.com/v1"
            )

        self.name = model
        self.base = base
        self.key = key
        self.model = model
        self._json = json
        self._urllib = urllib.request

        # 先探一条，拿到真实维度
        v = self.encode(["维度探测"])[0]
        self.dim = len(v)

    def encode(self, texts, batch_size=32):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            body = self._json.dumps({"model": self.model, "input": batch}).encode()
            req = self._urllib.Request(
                f"{self.base}/embeddings",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.key}",
                    "Content-Type": "application/json",
                },
            )
            with self._urllib.urlopen(req, timeout=60) as r:
                data = self._json.loads(r.read().decode())
            for item in data["data"]:
                v = item["embedding"]
                n = math.sqrt(sum(x * x for x in v))
                out.append([x / n for x in v] if n else v)
        return out


# ================================================================ 工厂
def get_encoder(backend=None) -> BaseEncoder:
    backend = (backend or os.getenv("EMBED_BACKEND") or "auto").lower()

    if backend == "hash":
        return HashEncoder()

    if backend in ("fastembed", "auto"):
        try:
            return FastEmbedEncoder(os.getenv("EMBED_MODEL") or None)
        except SystemExit:
            if backend == "fastembed":
                raise
            # auto 模式下，本地没装就退回哈希，保证整条链路不中断
            return HashEncoder()
        except ImportError:
            if backend == "fastembed":
                raise SystemExit("没装 fastembed：pip install fastembed")
            return HashEncoder()

    if backend == "api":
        return ApiEncoder()

    raise SystemExit(f"未知 EMBED_BACKEND={backend!r}，可选 hash / fastembed / api / auto")


if __name__ == "__main__":
    # 自检：打印维度、模长、以及"语义相似度"是否真的出现了
    enc = get_encoder()
    print(f"后端 {enc.name}  维度 {enc.dim}")

    pairs = [("滑窗裁剪", "滑窗裁剪"), ("滑窗裁剪", "摘要压缩"),
             ("学分", "总学分"), ("RAG", "检索增强生成")]
    vs = enc.encode([a for a, _ in pairs] + [b for _, b in pairs])
    n = len(pairs)
    for i, (a, b) in enumerate(pairs):
        s = sum(x * y for x, y in zip(vs[i], vs[n + i]))
        print(f"  cos({a!r:<10}, {b!r:<10}) = {s:.3f}")