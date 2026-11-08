"""server.py —— Day 5：把 chat 能力包成 HTTP 接口，带流式响应。

跑法（在 starter 目录下）：
    .venv\\Scripts\\python.exe -m uvicorn server:app --reload --port 8000

然后浏览器打开：
    http://127.0.0.1:8000/          ← 一个能流式对话的网页
    http://127.0.0.1:8000/docs      ← FastAPI 自动生成的接口文档（可以点着测）

今天要学的三件事：
    ① 路由：@app.get / @app.post 把 URL 绑到函数上
    ② 依赖：Depends 把「每个接口都要做的事」抽出来
    ③ 异步：async def + await，让等 IO 的时候不堵住别的请求

以及一件真正重要的：
    ④ 流式响应：StreamingResponse + async generator
"""

import json
import os
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

# 流式必须用 AsyncOpenAI，不能用同步的 OpenAI。
# 原因：同步 SDK 在 async 函数里调用会阻塞整个事件循环，
#       一个请求就把服务器卡住，其他请求全排队。
aclient = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    timeout=60,
    max_retries=0,
)

app = FastAPI(
    title="Agent 实习 · Day 5",
    description="把 chat 能力包成 HTTP 接口",
    version="0.1.0",
)

# 跨域：如果你以后把前端放到 localhost:3000，不加这个浏览器会拦请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
REQUEST_COUNT = {"n": 0}


# =====================================================================
# ② 依赖：Depends
#
# 为什么需要它？
#   真实项目里，几乎每个接口都要做同样的事：读配置、验 token、拿数据库连接。
#   写十遍就是十处 bug。Depends 让你写一次，所有接口自动带上。
# =====================================================================
def get_model_config():
    """假装是「从配置中心读当前用户的模型设置」。"""
    return {"model": MODEL, "temperature": 0.3}


# =====================================================================
# ① 路由
# =====================================================================
@app.get("/health")
async def health():
    """健康检查。上线后运维每 10 秒打一次，挂了就报警。"""
    return {
        "status": "ok",
        "model": MODEL,
        "uptime_seconds": round(time.time() - START_TIME, 1),
    }


@app.get("/config")
async def get_config(cfg: dict = Depends(get_model_config)):
    """看依赖注入的效果：函数体里没写任何取配置的代码，参数里就来了。"""
    return cfg


class Turn(BaseModel):
    """一轮历史对话。用 Literal 限死角色，防止前端传进奇怪的 role。"""

    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    """请求体的形状。Pydantic 会自动校验——这就是 Day 4 的知识。"""

    message: str = Field(..., min_length=1, max_length=2000, description="用户说的话")
    history: list[Turn] = Field(default_factory=list, description="之前的历史对话")
    temperature: float = Field(0.3, ge=0, le=2, description="0~2 之间")


def build_messages(req: "ChatRequest", system_prompt: str):
    """把 system + 历史 + 本次提问拼成 messages。

    注意：历史是**前端传上来的**。服务器不保存任何会话状态。
    这就是「无状态服务」——所有上下文由客户端带着走。
    """
    msgs = [{"role": "system", "content": system_prompt}]
    msgs.extend({"role": t.role, "content": t.content} for t in req.history)
    msgs.append({"role": "user", "content": req.message})
    return msgs


@app.post("/chat")
async def chat(req: ChatRequest, cfg: dict = Depends(get_model_config)):
    """非流式：等全部生成完，一次性返回。

    ⚠️ 注意：如果这里用同步的 client.chat.completions.create，
       整个服务器会被这一个请求卡住 2 秒。这就是为什么用 async。
    """
    REQUEST_COUNT["n"] += 1
    try:
        resp = await aclient.chat.completions.create(
            model=cfg["model"],
            messages=build_messages(req, "你是一个简洁的助手，回答不超过 80 字。"),
            temperature=req.temperature,
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as e:  # noqa: BLE001
        # 不要把原始异常直接抛给用户（可能含 Key、内部地址）
        raise HTTPException(status_code=502, detail=f"上游模型调用失败：{type(e).__name__}")

    choice = resp.choices[0]
    return {
        "reply": choice.message.content,
        "model": resp.model,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
        },
        "finish_reason": choice.finish_reason,
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request, cfg: dict = Depends(get_model_config)):
    """流式：一段一段往客户端推，格式是 SSE。

    这里用 async generator（async def + yield），
    StreamingResponse 会边收边发，不攒到最后。
    """

    async def event_generator():
        full = []
        aborted = False
        try:
            stream = await aclient.chat.completions.create(
                model=cfg["model"],
                messages=build_messages(req, "你是一个简洁的助手，回答不超过 150 字。"),
                temperature=req.temperature,
                stream=True,
                extra_body={"thinking": {"type": "disabled"}},
            )

            async for chunk in stream:
                # ★ 关键：用户关掉页面时，立刻停止，不要继续烧钱
                if await request.is_disconnected():
                    aborted = True
                    break

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    full.append(delta.content)
                    # SSE 格式：data: <一行内容>\n\n（两个换行才是一个完整事件）
                    yield f"data: {json.dumps({'text': delta.content}, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            # 生成中途失败：必须发一条 error 事件，前端才知道「为什么断了」
            yield f"data: {json.dumps({'error': f'上游模型调用失败：{type(e).__name__}'}, ensure_ascii=False)}\n\n"
            return

        if aborted:
            print("  [断开] 客户端已离开，停止生成")
            return

        # 结束时把用量一起发过去（前端可以显示花了多少）
        yield f"data: {json.dumps({'done': True, 'chars': len(''.join(full))}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 让 Nginx 别缓冲，否则流式会被攒成一坨
        },
    )


@app.get("/stats")
async def stats():
    return {"requests": REQUEST_COUNT["n"], "uptime": round(time.time() - START_TIME, 1)}


@app.get("/", response_class=HTMLResponse)
async def index():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    with open(path, encoding="utf-8") as f:
        return f.read()


# =====================================================================
# 直接 python server.py 也能跑（等价于 uvicorn server:app）
# =====================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
