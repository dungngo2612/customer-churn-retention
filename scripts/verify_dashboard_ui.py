"""Exercise the redesigned UI against the local model, using temporary databases.

Run from the project root: .venv/Scripts/python.exe scripts/verify_dashboard_ui.py
No existing campaign or task queue is written by this verification.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest

from churn_retention.adapters.database.campaigns.repository import SqliteCampaignRepository
from churn_retention.adapters.task_queue.queue import SqliteTaskQueue


def check_app(app: AppTest, label: str) -> None:
    errors = [exception.message for exception in app.exception]
    assert not errors, (label, errors)
    assert not list(app.error), (label, [item.value for item in app.error])
    print(f"PASS: {label}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="retention-ui-check-") as temporary:
        temporary = Path(temporary)
        campaign_repo = SqliteCampaignRepository(temporary / "campaigns.db")
        original_queue_init = SqliteTaskQueue.__init__

        def temporary_queue(self, db_path=None):
            original_queue_init(self, db_path or temporary / "queue.db")

        with (
            patch("churn_retention.modules.campaigns.use_cases.get_default_repository", return_value=campaign_repo),
            patch.object(SqliteTaskQueue, "__init__", temporary_queue),
        ):
            app = AppTest.from_file(str(ROOT / "src/churn_retention/dashboard/app.py"), default_timeout=90)
            app.run()
            check_app(app, "Tổng quan / model thật")
            for page in ("Phân tích rời bỏ", "Khách hàng", "Ngân sách & chiến dịch"):
                app.radio(key="workspace_nav").set_value(page).run()
                check_app(app, page)
            app.slider(key="e2e_budget_slider").set_value(17000).run()
            app.text_input(key="e2e_camp_name_input").set_value("Kiểm tra giữ chân — tiếng Việt có dấu").run()
            app.button(key="btn_save_e2e_camp").click().run()
            check_app(app, "Lưu chiến dịch trong database tạm")
            assert len(campaign_repo.list_all()) == 1
            assert app.get("download_button"), "Campaign export should be available"
            app.radio(key="workspace_nav").set_value("Khách hàng").run()
            app.text_input(key="customer_search").set_value("7590").run()
            app.radio(key="workspace_nav").set_value("Tổng quan").run()
            app.radio(key="workspace_nav").set_value("Khách hàng").run()
            assert app.text_input(key="customer_search").value == "7590"
            check_app(app, "Bộ lọc khách hàng được giữ khi đổi màn hình")
            app.radio(key="workspace_nav").set_value("Ngân sách & chiến dịch").run()
            assert app.slider(key="e2e_budget_slider").value == 17000
            assert app.text_input(key="e2e_camp_name_input").value == "Kiểm tra giữ chân — tiếng Việt có dấu"
            check_app(app, "Ngân sách và bản nháp chiến dịch được giữ khi đổi màn hình")
            print("All UI flows passed; user databases were not modified.")


if __name__ == "__main__":
    main()
