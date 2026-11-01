"""build_client.py —— 从 5 行到"能上生产"，一步一步把封装搭起来。

不要一口气看完。按 v1 → v7 的顺序，每次只跑一个，看清"这一步补了哪个洞、
又暴露了哪个新洞"。每加一步都只多几行代码。

跑法：
    .venv\\Scripts\\python.exe build_client.py 1
    .venv\\Scripts\\python.exe build_client.py 3
    ...
    .venv\\Scripts\\python.exe build_client.py 7

预算：v1、v2、v7 会真的成功调用；v3~v6 故意用 1 毫秒超时，不花钱。
"""

import os
import random
import sys
import time

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

# 读 .env —— 不加载的话 os.getenv 拿到的全是 None
load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

QUESTION = [{"role": "user", "content": "用一句话解释什么是超时。"}]


def new_client(**kw):
    """每次都新建一个客户端，方便演示不同参数。"""
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=0, **kw)


# =====================================================================
# v1  最裸的版本
#     洞：① 没超时——上游卡住就永远等 ② 没重试 ③ 没日志
# =====================================================================
def v1():
    client = new_client()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=QUESTION,
        extra_body={"thinking": {"type": "disabled"}},
    )
    print(resp.choices[0].message.content)


# =====================================================================
# v2  抽成函数
#     为什么：调用代码会散落在十个地方，改一次参数要改十处
#     洞：还是没超时、没重试、没日志
# =====================================================================
def v2(messages, model=MODEL):
    client = new_client()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return resp.choices[0].message.content


# =====================================================================
# v3  加超时 —— 只要一个参数
#     为什么：网络请求必须有一个"最多等多久"，否则程序会装死
#     洞：超时之后呢？直接崩了。用户看到一片红。
# =====================================================================
def v3():
    client = new_client(timeout=0.001)  # 故意设 1 毫秒，强制超时
    resp = client.chat.completions.create(
        model=MODEL,
        messages=QUESTION,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return resp.choices[0].message.content


# =====================================================================
# v4  捕获异常 —— 加 3 行 try/except
#     为什么：崩了要能控制住，至少给用户一句人话
#     洞：所有错误被一视同仁地吞掉。401 和超时是两回事，
#         前者永远好不了，后者等一等等就好。
# =====================================================================
def v4():
    client = new_client(timeout=0.001)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=QUESTION,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content
    except Exception as exc:  # noqa: BLE001
        print(f"  [v4] 捕获到 {type(exc).__name__}：{str(exc)[:60]}")
        return None


# =====================================================================
# v5  分类 —— 判断"这个错误值不值得重试"
#     这是一个纯函数：给它一个异常，回一个 True/False。
#     写完它就明白：重试的难点不在循环，在"判断"。
# =====================================================================
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def is_retryable(exc):
    """可重试 = 过一会儿再试有机会成功。"""
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False


def v5():
    client = new_client(timeout=0.001)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=QUESTION,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content
    except Exception as exc:  # noqa: BLE001
        print(f"  [v5] {type(exc).__name__} → 可重试？{is_retryable(exc)}")
        return None


# =====================================================================
# v6  重试循环 + 指数退避 + 抖动
#     加的是一个 while、一个 sleep、一个乘法。就这些。
#     洞：跑了一天，你不知道失败率多少、慢在哪、花了多少钱。
# =====================================================================
def v6(messages, max_retries=2, backoff_base=0.3):
    client = new_client(timeout=0.001)
    attempt = 0

    while True:
        attempt += 1
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                extra_body={"thinking": {"type": "disabled"}},
            )
            print(f"  [v6] 第 {attempt} 次成功")
            return resp.choices[0].message.content

        except Exception as exc:  # noqa: BLE001
            if not is_retryable(exc) or attempt > max_retries:
                print(f"  [v6] 第 {attempt} 次失败，不再重试（{type(exc).__name__}）")
                raise

            delay = backoff_base * (2 ** (attempt - 1)) * random.uniform(0.7, 1.3)
            print(f"  [v6] 第 {attempt} 次失败（{type(exc).__name__}），{delay:.2f}s 后重试")
            time.sleep(delay)


# =====================================================================
# v7  加日志 + 包成类
#     到这一步你需要"记住状态"（配置、统计、日志路径），
#     函数不够用了，所以要一个对象来装 —— 这就是"为什么包成类"。
# =====================================================================
class MiniClient:
    def __init__(self, timeout=30, max_retries=2, backoff_base=0.8, log_path="mini_calls.jsonl"):
        self.client = new_client(timeout=timeout)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.log_path = log_path
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        attempt = 0
        started = time.time()

        while True:
            attempt += 1
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                latency = time.time() - t0
                self._log(
                    ok=True,
                    attempt=attempt,
                    latency=latency,
                    prompt=resp.usage.prompt_tokens,
                    completion=resp.usage.completion_tokens,
                    total=time.time() - started,
                )
                return resp.choices[0].message.content

            except Exception as exc:  # noqa: BLE001
                latency = time.time() - t0
                self._log(
                    ok=False,
                    attempt=attempt,
                    latency=latency,
                    error=type(exc).__name__,
                    total=time.time() - started,
                )
                if not is_retryable(exc) or attempt > self.max_retries:
                    raise
                delay = self.backoff_base * (2 ** (attempt - 1)) * random.uniform(0.7, 1.3)
                time.sleep(delay)

    def _log(self, **fields):
        import json

        record = {"ts": time.strftime("%H:%M:%S"), **fields}
        line = json.dumps(record, ensure_ascii=False)
        print("    " + line)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# =====================================================================
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "1"

    print("=" * 62)
    print(f"运行 v{which}")
    print("=" * 62)

    if which == "1":
        print("→ 最裸的版本。注意：没有超时，上游卡住它会一直等。")
        v1()
    elif which == "2":
        print("→ 抽成函数了。调用方只需要传 messages。")
        print("回答：", v2(QUESTION))
    elif which == "3":
        print("→ 加了 timeout=0.001。马上就会抛异常，程序直接崩：")
        try:
            v3()
        except Exception as exc:  # noqa: BLE001
            print(f"  崩了：{type(exc).__name__}: {str(exc)[:80]}")
        print("   ↑ 这就是「没有 try/except」的真实后果")
    elif which == "4":
        print("→ 加了 try/except。不崩了，但把所有错误当一回事：")
        v4()
    elif which == "5":
        print("→ 加了 is_retryable()。现在能区分「过会再试」和「永远别试」：")
        v5()
    elif which == "6":
        print("→ 加了重试循环 + 退避。看它失败两次、每次间隔变长：")
        try:
            v6(QUESTION)
        except Exception as exc:  # noqa: BLE001
            print(f"  最终失败：{type(exc).__name__}")
    elif which == "7":
        print("→ 加日志 + 包成类。这次用正常超时，能看到一次成功调用的完整日志：")
        c = MiniClient()
        print("回答：", c.chat(QUESTION))
    else:
        print("可选 1~7")

    print()
    print("每一步只多了几行。所谓「工程能力」，就是这一步步补洞补出来的。")
