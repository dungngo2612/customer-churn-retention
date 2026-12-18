"""Local HTTP boundary for Tabler; the existing application owns business logic."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from churn_retention.modules.campaigns import use_cases as campaigns
from .service import ROOT, Scenario, Workbench, clean
from .outreach import ContactEvent, journal
from .demo_email import DemoEmail, send_demo, settings
from . import google_mail


class SaveRequest(BaseModel):
    name: str = Field(default="", max_length=180)
    request_id: uuid.UUID
    version: str


class VersionRequest(BaseModel):
    version: str
    action_code: str = Field(pattern="^A[1-3]$")


def csv_response(text, filename):
    return Response(text.encode("utf-8-sig"), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def create_app(workbench: Workbench | None = None, web_root: Path | None = None, *,
               allowed_hosts=None, public=False, sample=None):
    service = workbench or Workbench()
    web = web_root or ROOT / "app-cua-toi/web"
    app = FastAPI(title="Giữ chân khách hàng", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workbench = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or ["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_headers(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Yêu cầu phải đến từ ứng dụng đang mở."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        if public and request.url.path == "/":
            policy = response.headers["Content-Security-Policy"]
            response.headers["Content-Security-Policy"] = (
                policy.replace("script-src 'self'", "script-src 'self' https://accounts.google.com/gsi/client")
                .replace("connect-src 'self'", "connect-src 'self' https://accounts.google.com/gsi/")
                .replace("style-src 'self'", "style-src 'self' https://accounts.google.com/gsi/style")
                + "; frame-src https://accounts.google.com/gsi/")
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(ValueError)
    async def value_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(KeyError)
    async def key_error(_request, error):
        return JSONResponse({"detail": str(error).strip("'")}, status_code=404)

    @app.exception_handler(RequestValidationError)
    async def input_error(_request, error):
        fields = ", ".join(".".join(map(str, item["loc"][1:])) for item in error.errors())
        return JSONResponse({"detail": "Thông số chưa hợp lệ. Kiểm tra: " + fields}, status_code=422)

    @app.get("/_stcore/health")  # Compatibility for the existing Electron readiness probe.
    @app.get("/api/health")
    def health():
        return Response("ok", media_type="text/plain")

    @app.get("/api/overview")
    def overview():
        return {**service.overview(), "public_demo": public}

    @app.post("/api/scenario")
    def scenario(body: Scenario):
        return {**service.update_scenario(body), "public_demo": public}

    def filters(search="", action="interventions", risk="all", contract="all",
                internet="all", tech_support="all", payment="all", approval="all",
                sort="rank", scope="budgeted"):
        if (action not in {"all", "interventions", "A0", "A1", "A2", "A3"}
                or risk not in {"all", "high", "medium", "low"}
                or approval not in {"all", "approved", "pending"}
                or sort not in {"rank", "risk_desc", "net_desc", "charges_desc", "tenure_asc"}
                or scope not in {"unrestricted", "budgeted"}):
            raise ValueError("Bộ lọc chưa hợp lệ. Hãy chọn lại trong danh sách.")
        return dict(search=search, action=action, risk=risk, contract=contract,
                    internet=internet, tech_support=tech_support, payment=payment,
                    approval=approval, sort=sort, scope=scope)

    @app.get("/api/customers")
    def customers(page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=50),
                  search: str = "", action: str = "interventions", risk: str = "all", contract: str = "all",
                  internet: str = "all", tech_support: str = "all", payment: str = "all",
                  approval: str = "all", sort: str = "rank", scope: str = "budgeted"):
        return service.customer_page(page=page, page_size=page_size,
                                     **filters(search, action, risk, contract, internet, tech_support, payment, approval, sort, scope))

    @app.get("/api/customers/export")
    def customer_export(search: str = "", action: str = "interventions", risk: str = "all", contract: str = "all",
                        internet: str = "all", tech_support: str = "all", payment: str = "all",
                        approval: str = "all", sort: str = "rank", scope: str = "budgeted"):
        return csv_response(service.export_customers(
            **filters(search, action, risk, contract, internet, tech_support, payment, approval, sort, scope)),
            "khach-hang-giu-chan.csv")

    @app.get("/api/customers/{customer_id}")
    def customer_detail(customer_id: str):
        return service.customer_detail(customer_id)

    def local_mail_client(request: Request):
        return (request.client is not None
                and request.client.host in ("127.0.0.1", "::1")
                and request.url.hostname in ("127.0.0.1", "localhost")
                and not any(h in request.headers for h in (
                    "forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip")))

    if public:
        @app.post("/api/mail/unlock")
        def unlock_mail(request: Request, body: google_mail.Unlock):
            return google_mail.unlock(service, request, body)

        @app.post("/api/mail/lock")
        def lock_mail(request: Request):
            google_mail.check_origin(request)
            service.mail_until = 0
            return {"locked": True}

        @app.post("/api/customers/{customer_id}/gmail")
        def api_send(customer_id: str, request: Request, body: DemoEmail):
            return google_mail.send(service, customer_id, request, body)

    @app.get("/api/demo-email")
    def demo_mailbox(request: Request):
        if public:
            return {"recipient": "", "disabled": True}
        _, addresses, sender = settings(service.root)
        if sender:
            return {"recipient": addresses[0], "recipients": addresses, "provider": "Gmail",
                    "custom": local_mail_client(request)}
        return {"recipient": next(iter(addresses), "")}

    @app.post("/api/customers/{customer_id}/demo-email")
    def demo_delivery(customer_id: str, body: DemoEmail, request: Request):
        if public:
            raise HTTPException(403, "Bản demo không gửi email thật.")
        local = (local_mail_client(request)
                 and request.headers.get("origin") == str(request.base_url).rstrip("/")
                 and request.headers.get("content-type", "").split(";")[0] == "application/json")
        return send_demo(service, customer_id, body, local=local)

    @app.get("/api/customers/{customer_id}/contacts")
    def contact_history(customer_id: str, version: str):
        return journal(service, customer_id, version)

    @app.post("/api/customers/{customer_id}/contacts")
    def record_contact(customer_id: str, body: ContactEvent):
        return journal(service, customer_id, body.version, body)

    @app.post("/api/customers/{customer_id}/approve")
    def approve(customer_id: str, body: VersionRequest):
        return service.approve(customer_id, body.version, body.action_code)

    @app.delete("/api/customers/{customer_id}/approve")
    def unapprove(customer_id: str):
        return service.unapprove(customer_id)

    @app.get("/api/analysis")
    def analysis():
        return service.analysis()

    @app.get("/api/sensitivity")
    def sensitivity(scope: str = "budgeted"):
        return service.sensitivity(scope)

    @app.get("/api/objectives/compare")
    def compare_objectives():
        return service.compare_objectives()

    @app.get("/api/report")
    def report(scope: str = "budgeted"):
        if scope not in {"unrestricted", "budgeted"}:
            raise ValueError("Phạm vi báo cáo chưa hợp lệ.")
        overview = service.overview()
        summary = overview[scope]
        scenario = overview["scenario"]
        breakdown = overview["budget_breakdown" if scope == "budgeted" else "breakdown"]
        text = "# BÁO CÁO TÓM TẮT GIỮ CHÂN KHÁCH HÀNG\n\n"
        text += f"Dữ liệu: {overview['dataset']} ({overview['rows']:,} hồ sơ)\n\n"
        text += f"Mô hình: {overview['model_version']} · Phiên bản kịch bản: {overview['version']}\n\n"
        text += "Phạm vi: " + ("Trong ngân sách" if scope == "budgeted" else "Chưa giới hạn ngân sách") + "\n\n"
        text += f"Giả định: biên lợi nhuận {scenario['margin']:.1%}, kỳ hạn {scenario['horizon_months']} tháng; ngân sách {scenario['budget']:,.2f} USD.\n\n"
        report_objective = scenario['objective'] if scope == 'budgeted' else 'profit'
        text += "Mục tiêu: " + ("Tối đa giá trị ròng kỳ vọng" if report_objective == 'profit' else "Tối đa khách giữ thêm kỳ vọng, tổng giá trị ròng không âm") + ".\n\n"
        text += f"Khách giữ thêm kỳ vọng: {summary['expected_retained']:.3f} người (tổng p trước trừ p sau; mô phỏng, không phải số đã giữ thực tế).\n\n"
        text += f"- Đủ điều kiện: {summary['eligible']:,} khách (chưa rời bỏ, thời gian sử dụng > 0).\n"
        text += f"- Được đề xuất giữ chân: {summary['selected']:,} khách.\n"
        for label, key in (("Chi phí kỳ vọng", "cost"), ("Lợi ích gộp kỳ vọng", "benefit"), ("Giá trị ròng kỳ vọng", "net")):
            text += f"- {label}: {summary[key]:,.2f} USD.\n"
        text += "- ROI: " + (f"{summary['roi']:.2%}" if summary["roi"] is not None else "Không xác định (chi phí bằng 0)") + ".\n\n"
        if scope == 'budgeted':
            text += f"Bộ giải kế hoạch hiện tại: {overview['optimization']['solver']} · Trạng thái: {overview['optimization']['status']} · MIP gap: {overview['optimization']['mip_gap']}.\n\n"
        else:
            text += "Đây là tham khảo xét riêng từng khách theo giá trị ròng, không phải kế hoạch ILP đang áp dụng.\n\n"
        text += "| Gói | Tên | Khách | Chi phí (USD) | Giá trị ròng (USD) |\n|---|---|---:|---:|---:|\n"
        for row in breakdown:
            text += f"| {row['code']} | {row['name']} | {row['count']} | {row['cost']:.2f} | {row['net']:.2f} |\n"
        text += "\n## Tham số can thiệp\n\n"
        for action in scenario["actions"]:
            text += f"- {action['code']}: liên hệ {action['contact_cost']} USD; ưu đãi {action['offer_cost']} USD; tỷ lệ chấp nhận {action['acceptance_rate']:.1%}; giảm rủi ro khi chấp nhận {action['efficacy']:.1%}.\n"
        text += "\n## Công thức và cách hiểu\n\nV = Cước tháng × Kỳ hạn × Biên lợi nhuận; C = Liên hệ + u × Ưu đãi; r = u × e; B = p × r × V; ΔEV = B − C; ROI = ΔEV / C; p sau = p × (1 − r); p hòa vốn = C / (r × V).\n\n"
        text += "Đây là kết quả mô phỏng theo giả định, chưa phải lợi nhuận thực thu hoặc CLV đo lường. Phân bổ dùng quy hoạch nguyên tuyến tính (ILP) tìm nghiệm tối ưu toàn cục tối đa hóa tổng ΔEV trong ngân sách. A0 trong phương án ngân sách còn có thể do hết ngân sách. Báo cáo không thực hiện phê duyệt hay gửi ưu đãi.\n"
        filename = "bao-cao-giu-chan.md" if scope == "budgeted" else "bao-cao-tham-khao-khong-gioi-han.md"
        return Response(text.encode("utf-8-sig"), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/campaigns")
    def campaign_list():
        return [service.campaign_record(c) for c in campaigns.list_campaigns(service.repo())]

    @app.post("/api/campaigns")
    def save_campaign(body: SaveRequest):
        return service.save_campaign(body.name, str(body.request_id), body.version)

    @app.get("/api/campaigns/{campaign_id}")
    def campaign_detail(campaign_id: str, page: int = Query(1, ge=1)):
        return service.campaign_page(campaign_id, page)

    @app.post("/api/campaigns/{campaign_id}/export")
    def campaign_export(campaign_id: str):
        content = campaigns.export_campaign_csv(campaign_id, repository=service.repo())
        return csv_response(content, "chien-dich-" + campaign_id[:8] + ".csv")

    if public and sample is not None:
        @app.get("/api/dataset/sample")
        def sample_csv():
            return csv_response(sample.customers.head(100).to_csv(index=False), "telco-100.csv")

        @app.post("/api/dataset/reset")
        def restore_sample():
            return {**service.demo_dataset(sample), "public_demo": True}

    @app.post("/api/dataset")
    async def upload(file: UploadFile):
        content = await file.read((1 if public else 8) * 1024 * 1024 + 1)
        # Validation and inference are completed before changing the active dataset.
        from starlette.concurrency import run_in_threadpool
        if public:
            if sample is None:
                raise HTTPException(403, "Cần phiên dùng thử riêng.")
            if len(content) > 1024 * 1024:
                raise HTTPException(413, "CSV tối đa 1 MB.")
            result = await run_in_threadpool(service.demo_dataset, sample, content, file.filename or "")
            return {**result, "public_demo": True}
        return await run_in_threadpool(service.upload, content, file.filename or "khach-hang.csv")

    @app.get("/api/jobs")
    def jobs():
        if public:
            return []
        from churn_retention.adapters.task_queue.queue import SqliteTaskQueue
        return clean([j.to_dict() for j in SqliteTaskQueue(service.root / "data/task_queue.db").list_jobs(limit=10)])

    @app.post("/api/jobs")
    def run_job(force: bool = False):
        if public:
            raise HTTPException(403, "Tác vụ hệ thống đã tắt trong bản demo.")
        from churn_retention.adapters.task_queue.queue import SqliteTaskQueue
        from churn_retention.contracts.jobs.models import JobType, TaskJob
        from churn_retention.entrypoints.worker.worker import JobWorker, IdempotentPredictionStore
        service.ensure_loaded()
        if service.dataset_path is None or service.bundle_path is None:
            raise ValueError("Tác vụ lưu dự đoán cần tệp dữ liệu và model thật.")
        digest = __import__("hashlib").sha256(service.dataset_path.read_bytes()).hexdigest()
        key = f"scoring:{digest}:{service.model_version}" + (":" + str(uuid.uuid4()) if force else "")
        queue = SqliteTaskQueue(service.root / "data/task_queue.db")
        existing = queue.get_by_idempotency_key(key)
        if existing:
            return {"existing": True, "job": clean(existing.to_dict())}
        job = TaskJob.create(JobType.SCORING, key, {"dataset_path": str(service.dataset_path),
            "bundle_path": str(service.bundle_path), "scoring_run_id": "tabler-" + key.removeprefix("scoring:")})
        queue.enqueue(job)
        worker = JobWorker(queue, IdempotentPredictionStore(service.root / "data/predictions.db"))
        # Drain older pending jobs too; report the requested job rather than a different one.
        for _ in range(100):
            current = queue.get_job(job.job_id)
            if current.status.value not in {"PENDING", "RETRYING"}:
                break
            if worker.process_one() is None:
                break
        return {"existing": False, "job": clean(queue.get_job(job.job_id).to_dict())}

    @app.get("/")
    def index():
        if not (web / "index.html").is_file():
            raise HTTPException(503, "Chưa có giao diện Tabler trong app-cua-toi/web.")
        return FileResponse(web / "index.html")

    app.mount("/assets", StaticFiles(directory=web, check_dir=False), name="assets")
    return app
