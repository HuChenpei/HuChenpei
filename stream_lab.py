"""stream_lab.py —— Day 3：流式输出（SSE）到底是怎么一回事。

跑法（每个实验单独跑，避免一次等太久）：
    .venv\\Scripts\\python.exe stream_lab.py 1
    .venv\\Scripts\\python.exe stream_lab.py 2
    ...
    .venv\\Scripts\\python.exe stream_lab.py 5

五个实验：
    1. 体感对比：非流式 vs 流式，量出「首字延迟」
    2. flush 的必要性：为什么不加 flush 就看不到逐字
    3. chunk 结构解剖：delta 和 finish_reason 长什么样
    4. usage 的坑：流式默认不给你 token 数
    5. 原始 SSE：绕过 SDK，直接看服务器吐的字节

花费：全部跑完约 ¥0.005。
"""

import json
import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=0)

HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}


def stream_text(messages, **kw):
    """可复用的流式函数：边收边 yield，你可以直接拿去用。"""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        extra_body={"thinking": {"type": "disabled"}},
        **kw,
    )
    for chunk in stream:
        if not chunk.choices:      # 有些 chunk 的 choices 是空数组，必须判空
            continue
        delta = chunk.choices[0].delta
        if delta.content:          # 有些 chunk 只带 role 或 finish_reason，没有正文
            yield delta.content


# =====================================================================
# 实验 1：非流式 vs 流式，差在哪
# =====================================================================
def exp1_speed():
    print("=" * 62)
    print("实验 1：非流式 vs 流式 —— 差的是「首字延迟」")
    print("=" * 62)

    question = [{"role": "user", "content": "用大约 200 字介绍一下杭州的历史。"}]

    # ---------------- 非流式 ----------------
    print("-" * 62)
    print("【1. 非流式】现在开始请求。注意：接下来约 2 秒，屏幕上是空的。")
    print("-" * 62)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=question,
        extra_body={"thinking": {"type": "disabled"}},
    )
    total = time.time() - t0
    content = resp.choices[0].message.content
    print(content)
    print(f"\n  总耗时 {total:.2f}s，{len(content)} 字")
    print(f"  → 用户盯着空白屏幕，等了整整 {total:.2f} 秒才看到第一个字")

    # ---------------- 流式 ----------------
    print()
    print("-" * 62)
    print("【2. 流式】同一个问题。注意：这次字会一个一个冒出来。")
    print("-" * 62)
    t0 = time.time()
    first_at = None
    pieces = []
    for text in stream_text(question):
        if first_at is None:
            first_at = time.time() - t0
            print(f"[首字 {first_at:.2f}s] ", end="", flush=True)
        print(text, end="", flush=True)   # ← flush 让字真的即时出现
        pieces.append(text)
    total2 = time.time() - t0
    print()

    print(f"\n  首字延迟（TTFT）{first_at:.2f}s")
    print(f"  全部完成 {total2:.2f}s，共 {len(''.join(pieces))} 个字")
    print(f"  → 用户只等了 {first_at:.2f} 秒就看到字了")

    print(f"""
观察点（对照上面两段）：
  · 总耗时几乎一样（{total:.1f}s vs {total2:.1f}s）—— 模型的生成速度根本没变
  · 但"用户等待"从 {total:.1f}s 变成了 {first_at:.1f}s —— 这就是流式的全部价值
  · 所以衡量体验的指标是 TTFT（Time To First Token），不是总耗时
  · 如果你没看到字一个个冒出来，而是整段蹦出来的：
      先看 stream_lab.py 里有没有 print(..., flush=True)
      再确认终端没开「回放模式」
""")


# =====================================================================
# 实验 2：flush 到底是什么
# =====================================================================
def exp2_flush():
    print("=" * 62)
    print("实验 2：不加 flush，为什么看不到「逐字」")
    print("=" * 62)

    print("\n【不加 flush】字被攒在缓冲区里，最后一次性吐出来")
    for ch in "正在思考中，请稍候……":
        print(ch, end="")
        time.sleep(0.12)
    print()

    print("\n【加 flush】每个字都强制推送到屏幕")
    for ch in "正在思考中，请稍候……":
        print(ch, end="", flush=True)
        time.sleep(0.12)
    print()

    print(f"""
原理：
  · print() 默认把内容写进一个「缓冲区」，攒够了才真正输出
  · 这样快，但你想要「实时看到」时就不行了
  · flush=True 的意思是：别攒了，现在就推出去
  · 服务端也一样：不 flush 的话，字全积在服务器内存里

  ⚠️ 一个坑：在终端里直接跑，你可能会觉得两次没差别 ——
     因为终端是「行缓冲」，见到换行就刷。要看出区别，
     把输出重定向：  python stream_lab.py 2 > out.txt
     然后另开一个窗口 tail 这个文件。
""")


# =====================================================================
# 实验 3：chunk 到底长什么样
# =====================================================================
def exp3_chunks():
    print("=" * 62)
    print("实验 3：解剖 chunk —— delta 和 finish_reason")
    print("=" * 62)

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "说三个字：你好呀"}],
        stream=True,
        extra_body={"thinking": {"type": "disabled"}},
    )

    print("\n前 5 个 chunk 的原始结构：\n")
    count = 0
    last = None
    for chunk in stream:
        count += 1
        last = chunk
        if count <= 5:
            c = chunk.choices[0] if chunk.choices else None
            print(f"  chunk #{count}:", end="")
            if not chunk.choices:
                print("  choices 是空数组（心跳/结束包）")
                continue
            print(f" delta.content={c.delta.content!r}"
                  f" finish_reason={c.finish_reason!r}")

    print(f"\n一共收到 {count} 个 chunk")
    if last and last.choices:
        print(f"最后一个：finish_reason={last.choices[0].finish_reason!r}")
    print(f"""
观察点：
  · 正文在 delta.content 里，不是 message.content（这是和非流式最大的区别）
  · 第一个 chunk 的 content 是空字符串 —— 它只带 role
  · 最后一个 chunk 的 content 也是空的，只带 finish_reason
  · 所以代码里必须写 if delta.content: 再打印，否则会输出一堆空行
  · finish_reason 是 "stop" 表示正常结束；要是 "length" 就是被 max_tokens 截断了
""")


# =====================================================================
# 实验 4：流式下拿 token 数，要额外开一个开关
# =====================================================================
def exp4_usage():
    print("=" * 62)
    print("实验 4：流式默认不给你 usage —— 这是个大坑")
    print("=" * 62)

    messages = [{"role": "user", "content": "用一句话解释什么是 SSE。"}]

    print("\n【A：默认流式，不传 stream_options】")
    usage = None
    for chunk in client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        extra_body={"thinking": {"type": "disabled"}},
    ):
        if chunk.usage:
            usage = chunk.usage
    if usage:
        print(f"  拿到 usage：输入 {usage.prompt_tokens} tok / 输出 {usage.completion_tokens} tok")
        print(f"  这些字段也给了：prompt_cache_hit_tokens={usage.prompt_cache_hit_tokens}"
              f" prompt_cache_miss_tokens={usage.prompt_cache_miss_tokens}")
    else:
        print("  没拿到 usage")

    print("\n【B：显式加 stream_options={'include_usage': True}】")
    usage2 = None
    text = []
    try:
        for chunk in client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"thinking": {"type": "disabled"}},
        ):
            if chunk.usage:
                usage2 = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                text.append(chunk.choices[0].delta.content)
        if usage2:
            print(f"  usage：输入 {usage2.prompt_tokens} tok / 输出 {usage2.completion_tokens} tok")
        print(f"  回答：{''.join(text)[:60]}")
    except Exception as exc:  # noqa: BLE001
        print(f"  这个接口不支持 include_usage：{type(exc).__name__}")
        print("  → 那就只能自己估：中文大约 1 字 ≈ 0.6~1 token")

    print(f"""
观察点（先说个反直觉的实测结果）：
  · 这个接口【默认就返回 usage】，不用开 include_usage 也能拿到
    —— 和我原本的预期不一样，文档和现实经常有出入，所以必须实测

  · 但关键不在"开不开"，而在【位置】：
    usage 只出现在【最后一个 chunk】，而且那个 chunk 的 choices 是空数组。
    所以必须每一轮都检查 chunk.usage，不能只看第一次。

  · 为什么还要显式加 include_usage？
    因为不是所有 OpenAI 兼容接口都默认给。加了没有副作用，
    能兼容更多网关（OpenRouter、各种中转服务、vLLM）。

  · 更值钱的是这两个字段：prompt_cache_hit_tokens / prompt_cache_miss_tokens
    DeepSeek 有上下文缓存：相同的前缀第二次调用会命中缓存，
    输入价格从 $0.15/百万 直接降到 $0.003/百万 —— 便宜 50 倍。
    所以「把固定的 system prompt 放在最前面、不要夹变量」不只是整洁，是真省钱。
""")


# =====================================================================
# 实验 5：绕过 SDK，直接看 SSE 的原始字节
# =====================================================================
def exp5_raw_sse():
    print("=" * 62)
    print("实验 5：SSE 的原始样子 —— 没有魔法，就是几行文本")
    print("=" * 62)

    try:
        import httpx2 as httpx
    except ImportError:
        import httpx  # noqa: F401

    url = BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "数到三"}],
        "stream": True,
        "thinking": {"type": "disabled"},
    }

    print(f"\nPOST {url}")
    print("Content-Type: application/json")
    print("→ 服务器返回的 Content-Type 会是 text/event-stream\n")

    shown = 0
    with httpx.Client(timeout=60) as http:
        with http.stream("POST", url, headers=HEADERS, json=payload) as resp:
            print(f"响应状态：{resp.status_code}")
            print(f"Content-Type：{resp.headers.get('content-type')}")
            print(f"Transfer-Encoding：{resp.headers.get('transfer-encoding')}")
            print("\n原始字节流（前 12 行）：")
            for line in resp.iter_lines():
                if shown >= 12:
                    break
                shown += 1
                print(f"  {line[:90]}")

    print(f"""
观察点：
  · 每一行都是 `data: {{...JSON...}}` —— SSE 的格式就这么简单
  · 事件之间用空行分隔
  · 最后一行是 `data: [DONE]`，表示结束
  · 因为 Content-Type 是 text/event-stream，浏览器/客户端知道"别等全部收完，
    来一点处理一点"

  所以 SSE 的全部秘密是：
    ① 服务器不关连接，边算边写
    ② 约定一种格式（data: ...）
    ③ 客户端按行读，读到一行就处理一行

  浏览器里对应的是 EventSource 这个 API，一行代码就能接：
      const es = new EventSource('/chat');
      es.onmessage = e => process(e.data);
""")


EXPS = {
    "1": exp1_speed,
    "2": exp2_flush,
    "3": exp3_chunks,
    "4": exp4_usage,
    "5": exp5_raw_sse,
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "1"
    if which in EXPS:
        EXPS[which]()
    else:
        print(f"可选：{', '.join(EXPS)}")
