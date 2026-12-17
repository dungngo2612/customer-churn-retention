"""Demo mail with manual Gmail recipient entry on loopback only."""
import smtplib
import ssl
import time
from email.message import EmailMessage
from contextlib import closing
import hashlib
import http.client
import json
import os
import re
import sqlite3
from uuid import UUID, uuid4

from dotenv import dotenv_values
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .outreach import ContactEvent, journal


class DemoEmail(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: str
    action_code: str
    recipient: str = Field(max_length=254, pattern=r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
    subject: str = Field(min_length=1, max_length=150, pattern=r"^[^\r\n\x00]+$")
    text: str = Field(min_length=1, max_length=1600)


def settings(root):
    values = dotenv_values(root / ".env", interpolate=False, encoding="utf-8-sig")
    def read(name):
        return (os.getenv(name) or values.get(name) or "").strip()

    if read("GMAIL_SENDER") or read("GMAIL_APP_PASSWORD"):
        sender = read("GMAIL_SENDER")
        password = read("GMAIL_APP_PASSWORD").replace(" ", "")
        addresses = list(dict.fromkeys(x.strip() for x in read("DEMO_EMAIL_TO").split(",") if x.strip()))
        if (not re.fullmatch(r"[a-zA-Z]{16}", password) or not addresses or
                not all(re.fullmatch(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", a, re.ASCII)
                        for a in [sender, *addresses])):
            return "", [], ""
        return password, addresses, sender
    key = os.getenv("RESEND_API_KEY") or values.get("RESEND_API_KEY") or ""
    address = os.getenv("DEMO_EMAIL_TO") or values.get("DEMO_EMAIL_TO") or ""
    if not re.fullmatch(r"re_[A-Za-z0-9_-]+", key) or not re.fullmatch(
        r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", address, re.ASCII
    ):
        return "", [], ""
    return key, [address], ""


def gmail_delivery(root, sender, password, payload, token):
    message = EmailMessage()
    message["From"] = sender
    message["To"] = payload["to"][0]
    message["Subject"] = payload["subject"]
    message.set_content(payload["text"])
    path = root / "data" / "outreach.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS gmail_attempts(token TEXT PRIMARY KEY, ts REAL)")
        db.execute("DELETE FROM gmail_attempts WHERE ts < ?", (time.time() - 86400,))
        if not db.execute("INSERT OR IGNORE INTO gmail_attempts VALUES (?,?)", (token, time.time())).rowcount:
            raise HTTPException(409, "Đã có yêu cầu gửi giống hệt trong 24 giờ. Kiểm tra thư đã gửi.")
    submitted = False
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=10) as smtp:
            smtp.login(sender, password)
            submitted = True
            smtp.send_message(message)
    except OSError:
        if not submitted:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DELETE FROM gmail_attempts WHERE token=?", (token,))
            raise HTTPException(502, "Không kết nối được Gmail. Kiểm tra Gmail gửi và mật khẩu ứng dụng.") from None
        raise HTTPException(502, "Chưa xác nhận được kết quả. Kiểm tra thư đã gửi trong Gmail.") from None
    return uuid4()


def deliver(key, payload, token):
    conn = http.client.HTTPSConnection("api.resend.com", timeout=10)
    try:
        conn.request("POST", "/emails", body=json.dumps(payload), headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json",
            "Idempotency-Key": token, "User-Agent": "RetentionDemo/08",
        })
        response = conn.getresponse()
        if response.status in (401, 403):
            raise HTTPException(502, "Kiểm tra khóa gửi thư và email đăng ký Resend trong .env.")
        if response.status == 429:
            raise HTTPException(429, "Đã chạm giới hạn gửi của Resend. Hãy thử lại sau.")
        if not 200 <= response.status < 300:
            raise HTTPException(502, "Resend chưa chấp nhận email. Kiểm tra nhật ký trên Resend.")
        return UUID(json.loads(response.read())["id"])
    except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError):
        raise HTTPException(502, "Chưa xác nhận được kết quả. Kiểm tra Resend trước khi thử lại.") from None
    finally:
        conn.close()


def send_demo(service, customer_id, mail, *, local=False):
    key, addresses, sender = settings(service.root)
    if not key or (mail.recipient not in addresses and not (sender and local)):
        raise HTTPException(403, "Chỉ gửi thử đến email đã cấu hình trên máy.")
    payload = {"from": sender or "Nhom 10 <onboarding@resend.dev>", "to": [mail.recipient],
               "subject": "[Demo] " + mail.subject, "text": mail.text}
    token = hashlib.sha256(json.dumps([customer_id, mail.version, payload]).encode()).hexdigest()
    with service.lock:
        service.check_version(mail.version)
        _, allocation = service.calculate()
        selected = allocation.loc[allocation["customerID"] == customer_id, "action_code"]
        if selected.empty or selected.iloc[0] != mail.action_code:
            raise ValueError("Hồ sơ hoặc gói đã thay đổi. Hãy mở lại hồ sơ.")
        receipt = (gmail_delivery(service.root, sender, key, payload, token)
                   if sender else deliver(key, payload, token))
        provider = "Gmail" if sender else "Resend"
        event = ContactEvent(request_id=receipt, version=mail.version, action_code=mail.action_code,
                             channel="email", status="waiting", note=f"{provider} đã tiếp nhận email thử.")
        try:
            return journal(service, customer_id, mail.version, event)
        except sqlite3.Error:
            raise HTTPException(500, "Đã nhận thư nhưng chưa lưu được lịch sử. Không gửi lại.") from None
