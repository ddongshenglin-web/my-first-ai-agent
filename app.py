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

requests_by_ip = defaultdict(deque)
RATE_LIMIT = 10
WINDOW_SECONDS = 60


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list, max_length=4)


class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


def check_rate_limit(request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = requests_by_ip[client_ip]
    while bucket and now - bucket[0] > WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT:
        return False
    bucket.append(now)
    return True


def api_error(exc: Exception):
    message = str(exc).lower()
    if "401" in message or "api_key" in message or "unauthorized" in message:
        error = "API Key 无效或未正确配置，请检查服务器环境变量。"
    elif "429" in message or "quota" in message or "billing" in message:
        error = "API 额度不足或请求受限，请检查 OpenAI API 账户的 Billing 和使用限制。"
    elif "model" in message and ("not found" in message or "permission" in message):
        error = "当前模型不可用或没有访问权限，请检查模型设置及账户权限。"
    else:
        error = "AI 服务暂时出错，请稍后重试；如持续发生，请检查服务器日志。"
    return JSONResponse(status_code=502, content={"error": error})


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
    if not check_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "请求太频繁，请一分钟后再试。"})

    safe_history = []
    for item in payload.history[-12:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            safe_history.append({"role": role, "content": content[:4000]})

    user_content = [{"type": "input_text", "text": payload.message}]
    for image in payload.images:
        if not isinstance(image, str) or not image.startswith("data:image/") or len(image) > 7_000_000:
            return JSONResponse(status_code=400, content={"error": "图片格式不正确或文件过大，请选择 5MB 以内的图片。"})
        user_content.append({"type": "input_image", "image_url": image})

    messages = [
        {"role": "system", "content": "你是 My AI Agent，一个有帮助、诚实、清晰的中文 AI 助手。用户可能会发送图片，请认真观察图片内容并结合用户的问题回答。回答时尽量具体、易懂。"},
        *safe_history,
        {"role": "user", "content": user_content},
    ]
    try:
        client = OpenAI(api_key=api_key, timeout=90.0, max_retries=1)
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=messages,
        )
        return {"reply": response.output_text}
    except Exception as exc:
        return api_error(exc)


@app.post("/api/image")
async def generate_image(payload: ImageRequest, request: Request):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return JSONResponse(status_code=503, content={"error": "服务器尚未配置 OPENAI_API_KEY。"})
    if not check_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "请求太频繁，请一分钟后再试。"})

    try:
        client = OpenAI(api_key=api_key, timeout=180.0, max_retries=1)
        result = client.images.generate(
            model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2.5-flare"),
            prompt=payload.prompt,
            size="1024x1024",
            quality="medium",
            output_format="webp",
        )
        image_data = result.data[0].b64_json
        if not image_data:
            return JSONResponse(status_code=502, content={"error": "图片生成成功，但没有收到图片数据，请重试。"})
        return {"image": "data:image/webp;base64," + image_data, "prompt": payload.prompt}
    except Exception as exc:
        return api_error(exc)
