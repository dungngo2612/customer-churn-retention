"""Single-worker classroom demo. Never mount the local workbench's private data."""
import asyncio
import os
import secrets
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .app import create_app
from .service import Workbench, ROOT


def create_demo(source=None):
    host = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "localhost")
    allowed = [host, "localhost", "127.0.0.1", "healthcheck.railway.app", "testserver"]
    demo = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    demo.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)
    sessions = OrderedDict()
    gate = asyncio.Lock()
    base = source or Workbench(load_state=False)
    # Share the immutable sample and model. Imported frames belong to one session.
    def new_session():
        base.ensure_loaded()
        folder = tempfile.TemporaryDirectory(prefix="retention-")
        root = Path(folder.name)
        (root / "data").mkdir()
        work = Workbench(root=root)
        work.customers, work.predictions = base.customers, base.predictions
        work.predictor, work.model_version = base.predictor, base.model_version
        work.dataset_name, work.is_test_data = base.dataset_name, True
        return work, create_app(work, allowed_hosts=allowed, public=True, sample=base), folder

    @demo.get("/api/health")
    def health():
        return PlainTextResponse("ok")

    @demo.middleware("http")
    async def isolate(request: Request, call_next):
        path = request.url.path
        if path == "/api/health":
            return await call_next(request)
        if request.headers.get("host", "").split(":")[0] not in allowed:
            return PlainTextResponse("Unknown host", status_code=400)
        if path == "/" or path.startswith("/assets/"):
            return await call_next(request)
        if request.method not in ("GET", "HEAD"):
            if path not in ("/api/dataset", "/api/dataset/reset", "/api/scenario", "/api/campaigns", "/api/mail/unlock", "/api/mail/lock") and not (
                path.startswith("/api/customers/") and path.endswith(("/approve", "/contacts", "/gmail"))
                or path.startswith("/api/campaigns/") and path.endswith("/export")
            ):
                return JSONResponse({"detail": "Tính năng chỉ có trên máy cá nhân."}, status_code=403)
            length = request.headers.get("content-length", "0")
            limit = 1024 * 1024 + 16384 if path == "/api/dataset" else 16384
            if len(length) > 10 or not length.isdigit() or int(length) > limit or "transfer-encoding" in request.headers:
                return JSONResponse({"detail": "Yêu cầu quá lớn. CSV tối đa 1 MB."}, status_code=413)
        # One solver at a time. Keep large calculation caches for only two visitors.
        async with gate:
            now = time.monotonic()
            sid = request.cookies.get("demo_session", "")
            for old in list(sessions):
                if now - sessions[old][0] > 3600:
                    sessions.pop(old)[3].cleanup()
            fresh = sid not in sessions
            if fresh:
                if len(sessions) >= 40:
                    return JSONResponse({"detail": "Lớp đang có nhiều phiên. Hãy thử lại sau."}, status_code=503)
                sid = secrets.token_urlsafe(24)
                sessions[sid] = (now, *await run_in_threadpool(new_session))
            _, work, inner, tmp = sessions.pop(sid)
            sessions[sid] = (now, work, inner, tmp)
            for _, other, _, _ in list(sessions.values())[:-2]:
                other._cache_key = other._rec = other._alloc = other._comparison = None
            request.state.session_app = inner
            response = await call_next(request)
            if fresh:
                response.set_cookie("demo_session", sid, httponly=True, samesite="lax",
                                    secure=request.url.scheme == "https" or host != "localhost")
            return response

    static = create_app(base, allowed_hosts=allowed, public=True)

    async def dispatch(scope, receive, send):
        app = scope["state"].get("session_app", static)
        await app(scope, receive, send)

    demo.mount("/", dispatch)
    return demo
