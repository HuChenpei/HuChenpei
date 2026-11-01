"""llm_client.py —— 把 common.py 那个"裸调用"硬化成一个能上生产的封装。

Day 2 的第二件事。要加三样东西：

    ① 超时   —— 不然一个卡住的请求会拖死整个程序
    ② 重试   —— 网络抖一下、上游限流一下，不该让用户看到报错
    ③ 日志   —— 出问题时你要能还原"那次到底发生了什么"

跑法：
    .venv\\Scripts\\python.exe llm_client.py

它会做三件事：
    1. 正常调用一次
    2. 故意制造超时，看重试是怎么工作的
    3. 打印累计统计（调用次数 / token / 成本 / 重试次数）
    日志会写到 llm_calls.jsonl，打开看一眼。

核心设计原则（面试会问）：
    只有"可重试的错误"才重试。
    网络超时、429 限流、5xx 服务端错误 → 可以重试
    400 参数错、401 Key 错、404 地址错       → 重试一万次也没用，直接抛
"""

import json
import logging
import os
import random
import time

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from common import MODEL, PRICE_IN, PRICE_OUT

# ================================================================
# 哪些错误值得重试
# ================================================================
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

logger = logging.getLogger("llm")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


class LLMClient:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        model=MODEL,
        timeout=30.0,
        max_retries=3,
        backoff_base=0.8,
        log_path="llm_calls.jsonl",
    ):
        self.model = model
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.log_path = log_path
        self.client = OpenAI(
            api_key=api_key or os.getenv("LLM_API_KEY"),
            base_url=base_url or os.getenv("LLM_BASE_URL"),
            timeout=timeout,          # ① 超时：连接 + 读取的总上限
            max_retries=0,            # 关掉 SDK 自带重试，我们自己控制，才好记日志
        )
        self.stats = {
            "calls": 0,
            "retries": 0,
            "failures": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost": 0.0,
        }

    # ------------------------------------------------------------
    def _is_retryable(self, exc):
        """判断这个异常值不值得重试。这是整个封装最关键的一个函数。"""
        if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in RETRYABLE_STATUS
        return False

    # ------------------------------------------------------------
    def _write_log(self, record):
        """每次调用写一行 JSON，方便事后用 pandas 分析。"""
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------
    def chat(self, messages, temperature=0.2, **kwargs):
        """对外只暴露这一个方法。返回纯文本。"""
        self.stats["calls"] += 1
        attempt = 0
        started = time.time()

        while True:
            attempt += 1
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    extra_body={"thinking": {"type": "disabled"}},
                    **kwargs,
                )
                latency = time.time() - t0
                text = resp.choices[0].message.content or ""
                usage = resp.usage

                if usage:
                    self.stats["prompt_tokens"] += usage.prompt_tokens
                    self.stats["completion_tokens"] += usage.completion_tokens
                    self.stats["cost"] += (
                        usage.prompt_tokens / 1000 * PRICE_IN
                        + usage.completion_tokens / 1000 * PRICE_OUT
                    )

                logger.info(
                    f"  ✓ 第{attempt}次成功 · {latency:.2f}s · "
                    f"{usage.prompt_tokens if usage else '?'}→"
                    f"{usage.completion_tokens if usage else '?'} tok"
                )

                self._write_log(
                    {
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model": self.model,
                        "ok": True,
                        "attempt": attempt,
                        "latency": round(latency, 3),
                        "prompt_tokens": usage.prompt_tokens if usage else None,
                        "completion_tokens": usage.completion_tokens if usage else None,
                        "finish_reason": resp.choices[0].finish_reason,
                        "request_id": resp.id,
                        "total_latency": round(time.time() - started, 3),
                    }
                )
                return text

            except Exception as exc:  # noqa: BLE001
                latency = time.time() - t0
                retryable = self._is_retryable(exc)

                self._write_log(
                    {
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model": self.model,
                        "ok": False,
                        "attempt": attempt,
                        "latency": round(latency, 3),
                        "error": type(exc).__name__,
                        "error_msg": str(exc)[:200],
                        "retryable": retryable,
                    }
                )

                if not retryable:
                    self.stats["failures"] += 1
                    logger.info(f"  ✗ 第{attempt}次失败（不可重试：{type(exc).__name__}），直接抛出")
                    raise

                if attempt > self.max_retries:
                    self.stats["failures"] += 1
                    logger.info(f"  ✗ 重试 {self.max_retries} 次仍失败，放弃")
                    raise

                # ② 指数退避 + 抖动：0.8s → 1.6s → 3.2s，再随机 ±30%
                delay = self.backoff_base * (2 ** (attempt - 1))
                delay *= random.uniform(0.7, 1.3)
                self.stats["retries"] += 1
                logger.info(
                    f"  ⟳ 第{attempt}次失败（{type(exc).__name__}），"
                    f"{delay:.1f}s 后重试"
                )
                time.sleep(delay)

    # ------------------------------------------------------------
    def summary(self):
        s = self.stats
        return (
            f"调用 {s['calls']} 次 · 重试 {s['retries']} 次 · 失败 {s['failures']} 次\n"
            f"token：输入 {s['prompt_tokens']} / 输出 {s['completion_tokens']}\n"
            f"累计成本：¥{s['cost']:.4f}"
        )


# ================================================================
# 自测
# ================================================================
if __name__ == "__main__":
    print("=" * 62)
    print("测试 1：正常调用")
    print("=" * 62)
    good = LLMClient()
    print("回答：", good.chat([{"role": "user", "content": "用一句话说明什么是超时。"}]))
    print()

    print("=" * 62)
    print("测试 2：故意把超时设成 1 毫秒，看重试行为")
    print("=" * 62)
    bad = LLMClient(timeout=0.001, max_retries=2, backoff_base=0.3)
    try:
        bad.chat([{"role": "user", "content": "这句话永远不会成功。"}])
    except Exception as exc:  # noqa: BLE001
        print(f"最终异常：{type(exc).__name__}")

    print()
    print("=" * 62)
    print("测试 3：统计")
    print("=" * 62)
    print("正常客户端：")
    print(good.summary())
    print()
    print("超时客户端：")
    print(bad.summary())
    print()
    print("日志文件：llm_calls.jsonl（用记事本打开看一眼，每行一条记录）")
    print("=" * 62)

    # TODO(必须) 加熔断：
    #   连续失败 N 次后，直接拒绝请求一段时间（不再等超时），
    #   冷却后再放一个请求试探。三态：closed / open / half-open。
    #
    # TODO(加餐) 把日志接到 Langfuse，就能看到可视化的 trace 瀑布图。
