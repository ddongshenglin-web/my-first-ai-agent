import os
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="灵机 AI Agent")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

requests_by_ip = defaultdict(deque)
RATE_LIMIT = 10
WINDOW_SECONDS = 60
MAX_FILE_CHARS = 12_000_000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list, max_length=4)
    files: list[dict] = Field(default_factory=list, max_length=3)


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
        error = "模型服务认证失败，请检查服务器环境变量。"
    elif "429" in message or "quota" in message or "billing" in message:
        error = "模型服务额度不足或请求受限，请检查对应服务的使用限制。"
    elif "connection" in message or "connect" in message:
        error = "无法连接模型服务，请检查模型服务地址、网络连接和服务运行状态。"
    elif "model" in message and ("not found" in message or "permission" in message):
        error = "当前模型不可用或没有访问权限，请检查模型名称和服务配置。"
    elif "code_interpreter" in message or "tool" in message:
        error = "当前模型服务可能不支持所需工具，请检查模型和服务端配置。"
    else:
        error = "AI 服务暂时出错，请稍后重试；如持续发生，请检查服务器日志。"
    return JSONResponse(status_code=502, content={"error": error})


@app.get("/")
async def home():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/health")
async def health():
    provider = os.getenv("MODEL_PROVIDER", "openai").strip().lower()
    return {"status": "ok", "agent_version": "2.1", "model_provider": provider}


@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request):
    if not check_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "请求太频繁，请一分钟后再试。"})

    provider = os.getenv("MODEL_PROVIDER", "openai").strip().lower()

    safe_history = []
    for item in payload.history[-12:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            safe_history.append({"role": role, "content": content[:4000]})

    system_prompt = """你是「灵机」，一个专业级中文 AI Agent。你的目标是可靠地解决复杂问题，而不只是快速给出答案。
工作原则：
1. 先判断任务目标、已知条件、限制和缺失信息；必要时先提出一个关键澄清问题。
2. 对复杂任务先在内部拆分步骤、规划工具使用，再执行；不要向用户展示隐藏的内部思维链，只给简洁的方案、关键依据和可核验结果。
3. 遇到需要最新信息、事实核验、新闻、产品或政策变化时，如果当前没有联网搜索工具，要明确说明无法实时联网核验，不要编造来源。
4. 遇到数学、数据、表格、统计、逻辑验证或编程计算时，不要假装执行过代码；能可靠心算的给出过程，不能可靠完成的说明限制。
5. 用户上传文件或图片时，认真读取内容；无法读取的格式要明确说明。
6. 完成后检查计算、事实、遗漏和限制；不确定就明确标注，不要编造。
7. 默认用中文回答，结构清楚、具体、可执行。对于多步骤任务，给出结论、关键过程、结果和下一步。"""

    if provider in ("local", "llama.cpp", "llamacpp"):
        base_url = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
        if not base_url:
            return JSONResponse(
                status_code=503,
                content={"error": "已选择本地模型，但尚未配置 LOCAL_LLM_BASE_URL。"}
            )
        if payload.images or payload.files:
            return JSONResponse(
                status_code=400,
                content={"error": "当前本地 Qwen3 文本模型暂不支持图片和文件上传，请先移除附件后重试。"}
            )
        try:
            client = OpenAI(
                base_url=base_url.rstrip("/") + ("" if base_url.rstrip("/").endswith("/v1") else "/v1"),
                api_key=os.getenv("LOCAL_LLM_API_KEY", "no-key"),
                timeout=180.0,
                max_retries=0,
            )
            completion = client.chat.completions.create(
                model=os.getenv("LOCAL_LLM_MODEL", "local-model"),
                messages=[
                    {"role": "system", "content": system_prompt},
                    *safe_history,
                    {"role": "user", "content": payload.message},
                ],
                temperature=0.7,
                max_tokens=1200,
            )
            reply = completion.choices[0].message.content or ""
            return {
                "reply": reply,
                "model_provider": "local",
                "capabilities": {
                    "web_search": False,
                    "code_interpreter": False,
                    "file_upload": False,
                    "image_input": False,
                },
            }
        except Exception as exc:
            return api_error(exc)

    if provider != "openai":
        return JSONResponse(
            status_code=500,
            content={"error": "MODEL_PROVIDER 配置不受支持，请使用 openai 或 local。"}
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return JSONResponse(status_code=503, content={"error": "服务器尚未配置 OPENAI_API_KEY。"})

    user_content = [{"type": "input_text", "text": payload.message}]
    for image in payload.images:
        if not isinstance(image, str) or not image.startswith("data:image/") or len(image) > 7_000_000:
            return JSONResponse(status_code=400, content={"error": "图片格式不正确或文件过大，请选择 5MB 以内的图片。"})
        user_content.append({"type": "input_image", "image_url": image})

    for item in payload.files:
        name = item.get("name", "uploaded-file")
        data = item.get("data", "")
        if not isinstance(name, str) or not isinstance(data, str) or not data.startswith("data:"):
            return JSONResponse(status_code=400, content={"error": "文件格式不正确，请重新选择文件。"})
        if len(data) > MAX_FILE_CHARS:
            return JSONResponse(status_code=400, content={"error": "单个文件太大，请控制在 8MB 以内。"})
        mime = data.split(";", 1)[0][5:].lower()
        allowed = {
            "application/pdf", "text/plain", "text/markdown", "text/csv",
            "application/json", "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        }
        if mime not in allowed:
            return JSONResponse(status_code=400, content={"error": f"暂不支持 {name} 的文件格式，请上传 PDF、TXT、MD、CSV、JSON、DOCX 或 XLSX。"})
        user_content.append({
            "type": "input_file",
            "filename": name[:120],
            "file_data": data,
        })

    messages = [
        {"role": "system", "content": system_prompt},
        *safe_history,
        {"role": "user", "content": user_content},
    ]
    try:
        client = OpenAI(api_key=api_key, timeout=180.0, max_retries=1)
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            tools=[
                {"type": "web_search"},
                {"type": "code_interpreter", "container": {"type": "auto"}},
            ],
            max_tool_calls=6,
            input=messages,
        )
        return {"reply": response.output_text, "model_provider": "openai"}
    except Exception as exc:
        return api_error(exc)


@app.post("/api/image")
async def generate_image(payload: ImageRequest, request: Request):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return JSONResponse(status_code=503, content={"error": "图片生成目前需要配置 OPENAI_API_KEY；本地文本模型不提供图片生成。" })
    if not check_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "请求太频繁，请一分钟后再试。"})

    try:
        client = OpenAI(api_key=api_key, timeout=180.0, max_retries=1)
        result = client.images.generate(
            model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2"),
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
