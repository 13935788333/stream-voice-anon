# -*- coding: utf-8 -*-
"""Stream-Voice-Anon 匿名化 API 服务（FastAPI）。

接口：
  GET  /health        健康检查
  POST /anonymize     上传 src 音频（必填）+ ref 音频（可选多个），
                      参数 alpha/delay，返回匿名音频 wav。

环境变量：
  CKPT_PATH     checkpoint 路径（默认 pretrained_checkpoints/dual_ar_delay_0_8.pth）
  DEFAULT_REF   默认参考音频（未上传 ref 时使用，默认 test_waves/trump_0.wav）
  COMPILE       是否 torch.compile（默认 1）
  WARMUP        启动时是否预热一次推理触发 JIT 编译（默认 1）
  API_KEY       若设置，则 POST /anonymize 需要请求头 X-API-Key 匹配，否则返回 401；
                未设置则不鉴权（/health 与 /app/ 静态页始终不鉴权，方便演示）

启动：
  uvicorn app:app --host 0.0.0.0 --port 8000
"""
import os
import time
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.background import BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from streamvoiceanonplus.legacy import InferenceWrapper

CKPT = os.environ.get("CKPT_PATH", "pretrained_checkpoints/dual_ar_delay_0_8.pth")
DEFAULT_REF = os.environ.get("DEFAULT_REF", "test_waves/trump_0.wav")
COMPILE = os.environ.get("COMPILE", "1") == "1"
WARMUP = os.environ.get("WARMUP", "1") == "1"

app = FastAPI(title="Stream-Voice-Anon 匿名化 API", version="1.0.0")

# 允许前端（任意来源）跨域调用。不使用 Cookie/凭证，故选 allow_origins=["*"]。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

wrapper: Optional[InferenceWrapper] = None

# ---- 简易 API Key 鉴权（仅保护 /anonymize；/health、/app/ 不鉴权）----
API_KEY = os.environ.get("API_KEY", "")


@app.middleware("http")
async def check_api_key(request: Request, call_next):
    if API_KEY and request.method != "OPTIONS" and request.url.path.startswith("/anonymize"):
        if request.headers.get("X-API-Key") != API_KEY:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


# 托管前端静态页面：http://<host>:8000/app/
app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")


@app.on_event("startup")
def startup():
    global wrapper
    t0 = time.time()
    wrapper = InferenceWrapper(None, CKPT, compile_ar=COMPILE, model="base")
    print(f"[startup] model loaded in {time.time() - t0:.1f}s (compile={COMPILE})", flush=True)

    if WARMUP and os.path.exists("test_waves/azuma_0.wav") and os.path.exists(DEFAULT_REF):
        t1 = time.time()
        tmpdir = tempfile.mkdtemp(prefix="sva_warmup_")
        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir, exist_ok=True)
        wrapper.infer("test_waves/azuma_0.wav", DEFAULT_REF, out_dir=out_dir, delay=2, alpha=0.8)
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"[startup] warmup done in {time.time() - t1:.1f}s", flush=True)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": wrapper is not None,
        "default_ref": DEFAULT_REF,
        "compile": COMPILE,
        "auth_required": bool(API_KEY),
    }


def _save(upload: UploadFile, dirpath: str, name: str) -> str:
    p = os.path.join(dirpath, name)
    with open(p, "wb") as f:
        f.write(upload.file.read())
    return p


@app.post("/anonymize")
def anonymize(
    background: BackgroundTasks,
    src: UploadFile = File(...),
    ref: Optional[List[UploadFile]] = File(None),
    alpha: float = Form(0.8),
    delay: int = Form(2),
):
    if wrapper is None:
        raise HTTPException(503, "model not loaded yet")
    if not (0.0 <= alpha <= 1.0):
        raise HTTPException(400, "alpha must be in [0, 1]")
    if delay not in range(9):
        raise HTTPException(400, "delay must be in [0, 8]")

    tmpdir = tempfile.mkdtemp(prefix="sva_req_")
    try:
        src_path = _save(src, tmpdir, "src.wav")

        if ref:
            ref_paths = [_save(r, tmpdir, f"ref_{i}.wav") for i, r in enumerate(ref)]
        else:
            ref_paths = [DEFAULT_REF]

        out_dir = os.path.join(tmpdir, "out")
        os.makedirs(out_dir, exist_ok=True)

        wrapper.infer(src_path, ref_paths, out_dir=out_dir, delay=delay, alpha=alpha)

        outs = list(Path(out_dir).glob("*.wav"))
        if not outs:
            raise HTTPException(500, "no output generated")
        out_path = str(outs[0])
    except HTTPException:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise HTTPException(500, f"inference failed: {e}")

    background.add_task(shutil.rmtree, tmpdir, ignore_errors=True)
    return FileResponse(out_path, media_type="audio/wav", filename="anonymized.wav")


@app.get("/")
def index():
    return JSONResponse({
        "service": "Stream-Voice-Anon 匿名化 API",
        "endpoints": {
            "GET /health": "健康检查",
            "POST /anonymize": "上传 src(必填, multipart) + ref(可选, 可多个) + alpha(默认0.8) + delay(默认2)，返回匿名 wav",
        },
        "example": (
            "curl -X POST http://<host>:8000/anonymize "
            "-F 'src=@azuma_0.wav' -F 'alpha=0.8' -F 'delay=2' -o anon.wav"
        ),
    })
