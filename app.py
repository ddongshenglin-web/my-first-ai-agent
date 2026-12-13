import os
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="My AI Agent")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# Basic per-IP rate limit: 10 requests per minute per running server instance.
requests_by_ip = defaultdict(deque)
RATE_LIMIT = 10
WINDOW_SECONDS = 60

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)

@app.get("/")
async def home():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return JSONResponse(status_code=503, content={"error": "服务器尚未配置 OPENAI_API_KEY。"})

    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = requests_by_ip[client_ip]
    while bucket and now - bucket[0] > WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT:
        return JSONResponse(status_code=429, content={"error": "请求太频繁，请一分钟后再试。"})
    bucket.append(now)

    safe_history = []
    for item in payload.history[-12:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            safe_history.append({"role": role, "content": content[:4000]})

    messages = [
        {"role": "system", "content": "你是 My AI Agent，一个有帮助、诚实、清晰的中文 AI 助手。回答时尽量具体、易懂。"},
        *safe_history,
        {"role": "user", "content": payload.message},
    ]
    try:
        client = OpenAI(api_key=api_key, timeout=45.0, max_retries=1)
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=messages,
        )
        return {"reply": response.output_text}
    except Exception as exc:
        # Return a safe, user-friendly message; do not expose secrets or raw traces.
        message = str(exc).lower()
        if "401" in message or "api_key" in message or "unauthorized" in message:
            error = "API Key 无效或未正确配置，请检查服务器环境变量。"
        elif "429" in message or "quota" in message or "billing" in message:
            error = "API 额度不足或请求受限，请检查 OpenAI API 账户的 Billing 和使用限制。"
        elif "model" in message and ("not found" in message or "permission" in message):
            error = "当前模型不可用，请检查 OPENAI_MODEL 设置及模型访问权限。"
        else:
            error = "AI 服务暂时出错，请稍后重试；如持续发生，请检查服务器日志。"
        return JSONResponse(status_code=502, content={"error": error})
