"""Gmail API for the classroom demo. No persistent Google tokens or mail bodies."""
import base64
import hashlib
import hmac
import http.client
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from .demo_email import DemoEmail
from .outreach import ContactEvent, journal

LIMIT = 10
VN = timezone(timedelta(hours=7))
CLIENT = re.compile(r"[a-zA-Z0-9_-]+\.apps\.googleusercontent\.com")


class Unlock(BaseModel):
    pin: str = Field(max_length=32)
    client_id: str = Field(default="", max_length=180)


def today():
    return datetime.now(VN).date().isoformat()


def connect():
    directory = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    if not directory or not Path(directory).is_dir():
        raise HTTPException(503, "Chưa có ổ đĩa lưu hạn mức. Đã khóa gửi.")
    db = sqlite3.connect(Path(directory) / "limits.db")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS quota(day TEXT, fingerprint TEXT, PRIMARY KEY(day, fingerprint));
        CREATE TABLE IF NOT EXISTS attempts(ts REAL);
        CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY, client TEXT);
    """)
    return db


def remaining(db, day):
    return LIMIT - db.execute("SELECT count(*) FROM quota WHERE day=?", (day,)).fetchone()[0]


def check_origin(request):
    if (request.headers.get("origin") != str(request.base_url).rstrip("/") or
            request.headers.get("content-type", "").split(";")[0] != "application/json"):
        raise HTTPException(403, "Hãy mở trang demo chính thức.")


def unlock(work, request: Request, body: Unlock):
    check_origin(request)
    digest = os.getenv("MAIL_PIN_DIGEST", "").strip()
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise HTTPException(503, "Chưa thiết lập mã PIN.")
    with closing(connect()) as db, db:
        db.execute("DELETE FROM attempts WHERE ts < ?", (time.time()-600,))
        if db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= 5:
            raise HTTPException(429, "Quá nhiều lần nhập sai. Vui lòng thử lại sau 10 phút.")
        if not hmac.compare_digest(hashlib.sha256(body.pin.encode()).hexdigest(), digest):
            db.execute("INSERT INTO attempts VALUES (?)", (time.time(),))
            db.commit()
            raise HTTPException(403, "Mã PIN không đúng.")
        db.execute("DELETE FROM attempts")
        if body.client_id:
            if not CLIENT.fullmatch(body.client_id):
                raise HTTPException(400, "Cần Client ID loại Web, kết thúc bằng .apps.googleusercontent.com.")
            db.execute("INSERT OR REPLACE INTO config VALUES(1, ?)", (body.client_id,))
        row = db.execute("SELECT client FROM config WHERE id=1").fetchone()
        work.mail_until = time.monotonic()+900 if row else 0
        return {"client_id": row[0] if row else "", "remaining": remaining(db, today())}


def transmit(token, mail):
    message = EmailMessage()
    message["To"] = mail.recipient
    message["Subject"] = "[Demo] " + mail.subject
    message.set_content(mail.text)
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
    conn = http.client.HTTPSConnection("gmail.googleapis.com", timeout=10)
    try:
        conn.request("POST", "/gmail/v1/users/me/messages/send", json.dumps({"raw": raw}),
                     {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        return response.status
    except (OSError, http.client.HTTPException):
        return 0
    finally:
        conn.close()


def send(work, customer_id, request: Request, mail: DemoEmail):
    check_origin(request)
    if time.monotonic() >= getattr(work, "mail_until", 0):
        raise HTTPException(403, "Nhập lại PIN để mở quyền gửi trong 15 phút.")
    bearer = request.headers.get("authorization", "")
    if not re.fullmatch(r"Bearer [A-Za-z0-9._~+/=-]{10,4096}", bearer):
        raise HTTPException(401, "Vui lòng kết nối Gmail.")
    work.check_version(mail.version)
    _, alloc = work.calculate()
    selected = alloc.loc[alloc["customerID"] == customer_id, "action_code"]
    if selected.empty or selected.iloc[0] != mail.action_code:
        raise HTTPException(409, "Hãy mở lại hồ sơ để cập nhật gói.")
    day = today()
    fingerprint = hashlib.sha256(json.dumps([mail.recipient.lower(), mail.subject, mail.text]).encode()).hexdigest()
    with closing(connect()) as db:
        with db:
            db.execute("DELETE FROM quota WHERE day<>?", (day,))
            if remaining(db, day) <= 0:
                raise HTTPException(429, "Đã hết 10 thư hôm nay. Hạn mức mới lúc 0h giờ Việt Nam.")
            if not db.execute("INSERT OR IGNORE INTO quota VALUES (?,?)", (day, fingerprint)).rowcount:
                raise HTTPException(409, "Nội dung này đã được gửi hoặc đang chờ xác nhận. Kiểm tra Gmail.")
        status = transmit(bearer[7:], mail)
        if 400 <= status < 500:
            with db:
                db.execute("DELETE FROM quota WHERE day=? AND fingerprint=?", (day, fingerprint))
            raise HTTPException(502, "Google từ chối yêu cầu. Kiểm tra quyền Gmail API và kết nối lại.")
        if not 200 <= status < 300:
            raise HTTPException(502, "Chưa xác nhận được kết quả. Đã giữ một lượt. Kiểm tra Gmail trước khi gửi tiếp.")
        left = remaining(db, day)
    event = ContactEvent(request_id=uuid4(), version=mail.version, action_code=mail.action_code,
                         channel="email", status="waiting", note="Gmail API đã tiếp nhận email thử.")
    try:
        rows = journal(work, customer_id, mail.version, event)
    except sqlite3.Error:
        raise HTTPException(500, "Đã gửi nhưng không lưu được lịch sử. Không gửi lại.") from None
    return {"rows": rows, "remaining": left}
