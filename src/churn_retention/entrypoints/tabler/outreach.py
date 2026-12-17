"""Local contact journal. No contact details are added to model inputs."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ContactEvent(BaseModel):
    request_id: UUID
    version: str
    action_code: Literal["A0", "A1", "A2", "A3"]
    channel: Literal["email", "message", "phone"]
    status: Literal["waiting", "accepted", "declined", "callback", "unreachable"]
    note: str = Field(default="", max_length=500)
    callback: datetime | None = None


def journal(service, customer_id, version, event=None):
    with service.lock:
        service.check_version(version)
        _, allocation = service.calculate()
        selected = allocation.loc[allocation["customerID"] == customer_id, "action_code"]
        if selected.empty:
            raise KeyError("Không có khách này trong kế hoạch.")
        code = selected.iloc[0]
        dataset = service.dataset_digest
        if event:
            if code != event.action_code:
                raise ValueError("Gói đã thay đổi. Hãy mở lại hồ sơ.")
            if code == "A0" and event.status == "accepted":
                raise ValueError("A0 không có gói ưu đãi để nhận.")
            if event.status == "callback" and (
                not event.callback or not event.callback.tzinfo
                or event.callback <= datetime.now(timezone.utc)
            ):
                raise ValueError("Hãy chọn thời gian hẹn trong tương lai.")

        path = service.root / "data" / "outreach.db"
        path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("""CREATE TABLE IF NOT EXISTS contacts (
                request_id TEXT PRIMARY KEY, dataset TEXT, customer TEXT, version TEXT,
                action_code TEXT, channel TEXT, status TEXT, note TEXT, callback TEXT,
                created TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS contacts_by_id ON contacts(dataset, customer)")
            if event:
                callback = event.callback.isoformat() if event.status == "callback" else None
                db.execute("""INSERT INTO contacts VALUES (?,?,?,?,?,?,?,?,?,?)
                              ON CONFLICT(request_id) DO NOTHING""",
                           (str(event.request_id), dataset, customer_id, version, code,
                            event.channel, event.status, event.note.strip(), callback,
                            datetime.now(timezone.utc).isoformat()))
            return [dict(row) for row in db.execute(
                """SELECT action_code, channel, status, note, callback, created, version
                   FROM contacts WHERE dataset=? AND customer=? ORDER BY rowid DESC""",
                (dataset, customer_id))]
