"""Presentation adapter: reuse model, economics, SHAP and campaign use cases."""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from churn_retention.adapters.database.campaigns.repository import SqliteCampaignRepository
from churn_retention.modules.campaigns import use_cases as campaigns
from churn_retention.modules.campaigns.models import CampaignStatus
from churn_retention.modules.datasets.validate import validate_dataset
from churn_retention.modules.retention.budget import ALLOCATION_VERSION, select_actions_under_budget
from churn_retention.modules.retention.service_advisor import (
    FEATURE_LABELS_VI, build_service_advisory, service_channel_for_customer,
    summarize_extended_services,
)
from churn_retention.modules.retention.use_cases import (
    default_actions, evaluate_actions, recommend, sensitivity_by_margin,
)

ROOT = Path(__file__).resolve().parents[4]


class ActionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    code: str
    contact_cost: float = Field(ge=0, le=100000)
    offer_cost: float = Field(ge=0, le=100000)
    acceptance_rate: float = Field(ge=0, le=1)
    efficacy: float = Field(ge=0, le=1)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    margin: float = Field(default=.5, gt=0, le=1)
    horizon_months: int = Field(default=12, ge=1, le=120, strict=True)
    budget: float = Field(default=15000, ge=0, le=1e9)
    objective: Literal["profit", "retention"] = "profit"
    actions: list[ActionInput] = Field(default_factory=lambda: [
        ActionInput(**{k: getattr(a, k) for k in ("code", "contact_cost", "offer_cost", "acceptance_rate", "efficacy")})
        for a in default_actions() if not a.is_no_action
    ], min_length=3, max_length=3)

    def configured_actions(self):
        values = {a.code: a for a in self.actions}
        if set(values) != {"A1", "A2", "A3"}:
            raise ValueError("Cần đúng ba gói A1, A2, A3; không được trùng mã.")
        return tuple(
            a if a.is_no_action else replace(a, **values[a.code].model_dump(exclude={"code"}))
            for a in default_actions()
        )


def clean(value: Any) -> Any:
    """JSON null, rather than NaN/infinity or a misleading zero, for undefined ratios."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return clean(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def records(frame: pd.DataFrame) -> list[dict]:
    return clean(frame.to_dict("records"))


def totals(frame: pd.DataFrame) -> dict:
    active = frame[frame["action_code"] != "A0"]
    cost, benefit, net = (float(active[c].sum()) for c in ("cost", "benefit", "net_value"))
    return {
        "eligible": len(frame), "selected": len(active), "cost": cost,
        "benefit": benefit, "net": net, "roi": net / cost if cost > 0 else None,
        "high_risk": int((frame["churn_prob"] > .7).sum()),
        "expected_retained": float((frame["churn_prob"] - frame["churn_prob_after"]).sum()),
    }


class Workbench:
    def __init__(self, *, root: Path = ROOT, customers=None, predictions=None, repository=None, load_state=True):
        self.root = root
        self.lock = threading.RLock()
        self.repository = repository
        self.customers = customers.copy() if customers is not None else None
        self.predictions = predictions.copy() if predictions is not None else None
        self.predictor = None
        self.model_version = "fixture" if predictions is not None else ""
        self.dataset_name = "Dữ liệu kiểm thử" if customers is not None else "telco_churn.csv"
        self.is_test_data = customers is not None
        self.dataset_path = None
        self.bundle_path = None
        self.scenario = Scenario()
        self.state_file = root / "data" / "tabler-ui-state.json"
        self._cache_key = None
        self._rec = self._alloc = None
        self._approvals = {}
        self._comparison = None
        if load_state and customers is None and self.state_file.is_file():
            saved = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.scenario = Scenario.model_validate(saved.get("scenario", {}))
            filename = saved.get("upload")
            if filename and Path(filename).name == filename:
                candidate = root / "data" / "tabler-uploads" / filename
                if candidate.is_file():
                    self.dataset_path = candidate
                    self.dataset_name = saved.get("dataset_name", filename)

    def repo(self):
        if self.repository is None:
            self.repository = SqliteCampaignRepository(self.root / "data" / "campaigns.db")
        return self.repository

    def ensure_loaded(self):
        if self.customers is not None and self.predictions is not None:
            return
        with self.lock:
            if self.customers is not None and self.predictions is not None:
                return
            path = self.dataset_path or next((p for p in (
                self.root / "data/raw/telco_churn.csv", self.root / "data/telco_churn.csv",
                self.root / "telco_churn.csv",
            ) if p.is_file()), None)
            if path is None:
                raise ValueError("Chưa có dữ liệu Telco. Thêm telco_churn.csv vào thư mục data rồi thử lại.")
            from churn_retention.adapters.predictor.bundle_predictor import BundlePredictor
            bundle = next((p.parent for folder in ("bundles", "bundle")
                           for p in sorted((self.root / "artifacts" / folder).glob("**/model.pkl"))), None)
            if bundle is None:
                raise ValueError("Chưa tìm thấy model.pkl trong artifacts/bundles. Hãy kiểm tra model bundle.")
            predictor = BundlePredictor()
            predictor.load(str(bundle))
            frame = self.read_csv(path.read_bytes())
            predictions = self.predict(frame, predictor)
            self.predictor, self.bundle_path = predictor, bundle
            self.customers, self.predictions, self.dataset_path = frame, predictions, path
            self.model_version = predictor.model_version

    @staticmethod
    def read_csv(content: bytes) -> pd.DataFrame:
        try:
            frame = pd.read_csv(io.BytesIO(content), dtype={"customerID": str})
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            raise ValueError("Không đọc được CSV UTF-8. Kiểm tra mã hóa và dấu phân cách của tệp.") from error
        if "TotalCharges" in frame:
            # The original Telco file has blank accumulated charges for new customers.
            # Do not turn arbitrary malformed values into zero and change model inputs silently.
            values = frame["TotalCharges"].astype("string").str.strip()
            new_customer = pd.to_numeric(frame.get("tenure"), errors="coerce") == 0
            blank = values.isna() | values.eq("")
            frame["TotalCharges"] = pd.to_numeric(values.mask(blank & new_customer, "0"), errors="coerce")
        report = validate_dataset(frame)
        if not report.is_valid:
            issues = "; ".join(f"{e.column}: {e.reason}" for e in report.errors[:5])
            raise ValueError("CSV chưa đúng cấu trúc Telco. " + issues)
        if frame.empty:
            raise ValueError("CSV không có khách hàng. Hãy chọn tệp có dữ liệu.")
        for column in ("tenure", "MonthlyCharges", "TotalCharges"):
            numeric = pd.to_numeric(frame[column], errors="coerce")
            if not numeric.map(math.isfinite).all():
                raise ValueError(f"Cột {column} có giá trị không hữu hạn hoặc không phải số.")
            frame[column] = numeric
        frame["Churn"] = frame["Churn"].astype(str).str.lower().map({"yes":"Yes","true":"Yes","1":"Yes","no":"No","false":"No","0":"No"})
        return frame

    @staticmethod
    def predict(frame, predictor):
        probabilities = predictor.predict_batch(
            features=frame.drop(columns=[c for c in ("customerID", "Churn") if c in frame]),
            customer_ids=frame["customerID"].tolist(),
        )
        return pd.DataFrame({"customer_id": frame["customerID"].tolist(), "churn_prob": probabilities})

    def persist(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        upload = self.dataset_path.name if self.dataset_path and self.dataset_path.parent.name == "tabler-uploads" else None
        state = {"scenario": self.scenario.model_dump(), "upload": upload, "dataset_name": self.dataset_name}
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.state_file)

    def demo_dataset(self, sample, content=None, name=""):
        """Validate and calculate in isolation before switching this session."""
        import copy
        import csv
        import re

        candidate = copy.copy(self)
        candidate._cache_key = None
        candidate._approvals = {}
        candidate.is_test_data = content is None
        if content is None:
            candidate.customers, candidate.predictions = sample.customers, sample.predictions
            candidate.dataset_name = sample.dataset_name
        else:
            if not name.lower().endswith(".csv") or len(name) > 150 or "\x00" in name:
                raise ValueError("Chọn tệp .csv có tên ngắn hơn 151 ký tự.")
            try:
                rows = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
                header = next(rows, [])
                if len(header) != len(sample.customers.columns) or set(header) != set(sample.customers.columns):
                    raise ValueError("Cần đúng các cột Telco. Hãy tải CSV mẫu để đối chiếu.")
                for i, row in enumerate(rows, 1):
                    if i > 1000:
                        raise ValueError("Bản demo hỗ trợ tối đa 1.000 hồ sơ mỗi tệp.")
                    if len(row) != len(header) or any(len(v) > 128 or "\x00" in v for v in row):
                        raise ValueError(f"Dòng {i+1} sai số cột hoặc có ô không hợp lệ.")
            except (csv.Error, UnicodeDecodeError) as exc:
                raise ValueError("Cần CSV UTF-8, phân cách bằng dấu phẩy.") from exc
            frame = self.read_csv(content)
            ids = frame["customerID"]
            if ids.duplicated().any() or not ids.str.fullmatch(r"[\w.\[\]-]{1,64}", na=False).all() or ids.str.startswith(("-", ".")).any():
                raise ValueError("Mã khách phải duy nhất, bắt đầu bằng chữ hoặc số và không chứa ký tự đặc biệt.")
            if not ((frame["Churn"] == "No") & (frame["tenure"] > 0)).any():
                raise ValueError("Cần ít nhất một khách chưa rời bỏ và đã sử dụng dịch vụ trên 0 tháng.")
            candidate.customers = frame
            candidate.predictions = self.predict(frame, self.predictor)
            candidate.dataset_name = Path(name.replace("\\", "/")).name
        result = candidate.overview()
        self.__dict__.update(vars(candidate))
        return result

    def upload(self, content: bytes, name: str):
        self.ensure_loaded()
        if len(content) > 8 * 1024 * 1024:
            raise ValueError("Tệp quá lớn. Vui lòng chọn CSV không quá 8 MB.")
        frame = self.read_csv(content)
        predictions = self.predict(frame, self.predictor)
        target = self.root / "data/tabler-uploads" / (hashlib.sha256(content).hexdigest() + ".csv")
        with self.lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            self.customers, self.predictions, self.dataset_path = frame, predictions, target
            self.dataset_name = Path(name.replace("\\", "/")).name
            self.is_test_data = False
            self._cache_key = None
            self.persist()
            return self.overview()

    def calculate(self):
        self.ensure_loaded()
        with self.lock:
            key = ALLOCATION_VERSION + self.scenario.model_dump_json()
            if self._cache_key != key:
                actions = self.scenario.configured_actions()
                self._rec = recommend(self.customers, self.predictions, actions, self.scenario.margin, self.scenario.horizon_months)
                self._alloc = select_actions_under_budget(
                    self.customers, self.predictions, self.scenario.budget, actions,
                    self.scenario.margin, self.scenario.horizon_months,
                    objective=self.scenario.objective,
                )
                digest = hashlib.sha256(self.customers.to_csv(index=False).encode()).hexdigest()
                self.dataset_digest = digest
                self.version = hashlib.sha256((key + digest + self.model_version).encode()).hexdigest()[:20]
                self._cache_key = key
                self._comparison = None
            return self._rec, self._alloc

    def update_scenario(self, scenario: Scenario):
        scenario.configured_actions()
        with self.lock:
            previous = self.scenario
            self.scenario = scenario
            try:
                self.calculate()
                self.persist()
            except Exception:
                self.scenario = previous
                self._cache_key = None
                raise
            return self.overview()

    def breakdown(self, frame):
        rows = []
        for a in self.scenario.configured_actions():
            subset = frame[frame["action_code"] == a.code]
            rows.append({"code": a.code, "name": a.name, "count": len(subset),
                         "cost": float(subset["cost"].sum()), "benefit": float(subset["benefit"].sum()),
                         "net": float(subset["net_value"].sum())})
        return rows

    def _approved_ids(self) -> set[str]:
        return {cid for cid, item in self._approvals.items() if item.get("version") == self.version}

    def overview(self):
        rec, alloc = self.calculate()
        selected = rec[rec["action_code"] != "A0"]
        contact = sum(int((selected["action_code"] == a.code).sum()) * a.contact_cost
                      for a in self.scenario.configured_actions() if not a.is_no_action)
        unrestricted = totals(rec)
        probs = alloc["churn_prob"]
        intervened = alloc["action_code"] != "A0"
        risk_masks = [
            ("high", "Cao (> 70%)", probs > .7),
            ("medium", "Trung bình (40–70%)", probs.between(.4, .7)),
            ("low", "Thấp (< 40%)", probs < .4),
        ]
        risk_distribution = [
            {"key": key, "label": label, "count": int(mask.sum()), "selected": int((mask & intervened).sum())}
            for key, label, mask in risk_masks
        ]
        return clean({
            "version": self.version, "dataset": self.dataset_name, "rows": len(self.customers),
            "model_version": self.model_version, "is_test_data": self.is_test_data,
            "scenario": self.scenario.model_dump(), "unrestricted": unrestricted,
            "budgeted": {**totals(alloc), "limit": self.scenario.budget},
            "approved_count": len(self._approved_ids()),
            "risk_distribution": risk_distribution,
            "optimization": alloc.attrs["optimization"],
            "breakdown": self.breakdown(rec), "budget_breakdown": self.breakdown(alloc),
            "cashflow": {"benefit": unrestricted["benefit"], "contact": contact,
                         "offers": unrestricted["cost"] - contact, "net": unrestricted["net"]},
            "priority": records(alloc[alloc["action_code"] != "A0"].head(10)),
            "action_names": {a.code: a.name for a in self.scenario.configured_actions()},
        })

    def filtered_customers(self, *, search="", action="interventions", risk="all", contract="all",
                           internet="all", tech_support="all", payment="all", approval="all",
                           sort="rank", scope="budgeted"):
        rec, alloc = self.calculate()
        result = (alloc if scope == "budgeted" else rec).merge(
            self.customers, on="customerID", how="left", validate="one_to_one")
        if search:
            result = result[result["customerID"].str.contains(search.strip(), case=False, regex=False)]
        if action == "interventions":
            result = result[result["action_code"] != "A0"]
        elif action in ("A0", "A1", "A2", "A3"):
            result = result[result["action_code"] == action]
        if risk == "high": result = result[result["churn_prob"] > .7]
        elif risk == "medium": result = result[result["churn_prob"].between(.4, .7)]
        elif risk == "low": result = result[result["churn_prob"] < .4]
        if contract != "all": result = result[result["Contract"] == contract]
        if internet != "all": result = result[result["InternetService"] == internet]
        if tech_support != "all": result = result[result["TechSupport"] == tech_support]
        if payment != "all": result = result[result["PaymentMethod"] == payment]
        approved_ids = self._approved_ids()
        if approval == "approved":
            result = result[result["customerID"].isin(approved_ids)]
        elif approval == "pending":
            result = result[~result["customerID"].isin(approved_ids)]
        if sort == "risk_desc":
            result = result.sort_values(["churn_prob", "net_value"], ascending=[False, False])
        elif sort == "net_desc":
            result = result.sort_values(["net_value", "churn_prob"], ascending=[False, False])
        elif sort == "charges_desc":
            result = result.sort_values(["MonthlyCharges", "churn_prob"], ascending=[False, False])
        elif sort == "tenure_asc":
            result = result.sort_values(["tenure", "churn_prob"], ascending=[True, False])
        return result

    def customer_page(self, *, page=1, page_size=10, **filters):
        frame = self.filtered_customers(**filters)
        pages = max(1, math.ceil(len(frame) / page_size))
        page = min(max(1, page), pages)
        start = (page - 1) * page_size
        columns = ["rank", "customerID", "action_code", "action_name", "churn_prob", "MonthlyCharges", "Contract", "tenure", "proxy_value", "cost", "benefit", "net_value", "breakeven_prob", "churn_prob_after"]
        approved_ids = self._approved_ids()
        items = records(frame.iloc[start:start + page_size][columns])
        for item in items:
            item["approved"] = item["customerID"] in approved_ids
        return {"items": items, "total": len(frame), "approval_count": len(approved_ids),
                "page": page, "pages": pages, "page_size": page_size, "version": self.version}

    def customer_detail(self, customer_id):
        with self.lock:
            return self._customer_detail(customer_id)

    def _customer_detail(self, customer_id):
        rec, alloc = self.calculate()
        recommendation = rec[rec["customerID"] == customer_id]
        if recommendation.empty:
            raise KeyError("Khách hàng không nằm trong danh sách đủ điều kiện xét giữ chân.")
        customer = self.customers[self.customers["customerID"] == customer_id]
        row = customer.iloc[0]
        individual_option = recommendation.iloc[0]
        option = alloc[alloc["customerID"] == customer_id].iloc[0]
        options = evaluate_actions(customer, self.predictions[self.predictions["customer_id"] == customer_id],
                                   self.scenario.configured_actions(), self.scenario.margin, self.scenario.horizon_months)
        shap = None
        if self.predictor is not None:
            from churn_retention.ml.explainability.shap_explainer import explain_single_customer_shap
            shap = explain_single_customer_shap(self.predictor, row)
        advisory = build_service_advisory(row.to_dict(), option.to_dict(), shap)
        if self.scenario.objective == "retention" and option["net_value"] < 0:
            advisory = replace(advisory, recommendation_summary=(
                f"Gói {option['action_code']} thuộc kế hoạch ưu tiên giữ khách; "
                f"giá trị ròng riêng khách là {option['net_value']:.2f} USD. "
                "Tổng giá trị ròng kế hoạch không âm. Nhân viên xem xét trước khi duyệt."
            ))
        if option["action_code"] == "A0" and individual_option["action_code"] != "A0":
            advisory = replace(advisory, recommendation_summary=(
                "Khách hàng chưa được phân bổ gói trả phí trong kế hoạch hiện tại. "
                "Tiếp tục chăm sóc tiêu chuẩn; có thể xem các gói khác trong phần so sánh."
            ))
        return clean({"customer": row.to_dict(), "recommendation": option.to_dict(),
                      "individual_recommendation": individual_option.to_dict(),
                      "budget_recommendation": option.to_dict(),
                      "plan": {"scope": "budgeted", "budget": self.scenario.budget,
                               "objective": self.scenario.objective,
                               "label": "Kế hoạch hiện tại"},
                      "options": records(options), "shap": records(shap) if shap is not None else [],
                      "advisory": asdict(advisory), "feature_labels": FEATURE_LABELS_VI,
                      "approval": self._approvals.get(customer_id), "version": self.version})

    def approve(self, customer_id, version, action_code):
        with self.lock:
            self.check_version(version)
            _, allocation = self.calculate()
            match = allocation[allocation["customerID"] == customer_id]
            if match.empty:
                raise KeyError("Không tìm thấy khách hàng trong kế hoạch hiện tại.")
            chosen = match.iloc[0]
            if chosen["action_code"] == "A0":
                raise ValueError("Khách này chưa được chọn gói trả phí trong kế hoạch hiện tại.")
            if chosen["action_code"] != action_code:
                raise ValueError("Gói đang xem không trùng kế hoạch hiện tại. Hãy mở lại hồ sơ trước khi duyệt.")
            approval = {"customer_id": customer_id, "action_code": chosen["action_code"],
                        "scope": "budgeted", "version": self.version,
                        "created_at": datetime.now(timezone.utc).isoformat()}
            self._approvals[customer_id] = approval
            return approval

    def unapprove(self, customer_id):
        with self.lock:
            self._approvals.pop(customer_id, None)
            return {"customer_id": customer_id, "approved": False, "approval_count": len(self._approved_ids())}

    def analysis(self):
        self.ensure_loaded()
        frame = self.customers
        observed = frame["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
        groups = {}
        for name in ("Contract", "InternetService", "TechSupport", "PaymentMethod"):
            data = pd.DataFrame({"group": frame[name], "churn": observed})
            grouped = data.groupby("group", dropna=False)["churn"].agg(["mean", "count"]).reset_index()
            groups[name] = records(grouped)
        importance = []
        if self.predictor is not None:
            from churn_retention.ml.explainability.shap_explainer import get_global_feature_importances
            importance = records(get_global_feature_importances(self.predictor).head(10))
        return clean({"rows": len(frame), "observed_churn": int(observed.sum()),
                      "observed_rate": float(observed.mean()), "monthly_mean": float(frame["MonthlyCharges"].mean()),
                      "tenure_mean": float(frame["tenure"].mean()), "groups": groups,
                      "importance": importance, "feature_labels": FEATURE_LABELS_VI})

    def sensitivity(self, scope="budgeted"):
        self.ensure_loaded()
        if scope not in {"budgeted", "unrestricted"}:
            raise ValueError("Phạm vi phân tích chưa hợp lệ.")
        with self.lock:
            margins = sorted({.2, .3, .4, .5, self.scenario.margin})
            if scope == "unrestricted":
                rows = records(sensitivity_by_margin(self.customers, self.predictions, margins=margins,
                               actions=self.scenario.configured_actions(), horizon_months=self.scenario.horizon_months))
            else:
                rows = []
                for margin in margins:
                    allocation = select_actions_under_budget(
                        self.customers, self.predictions, self.scenario.budget,
                        self.scenario.configured_actions(), margin, self.scenario.horizon_months,
                        objective=self.scenario.objective)
                    summary = totals(allocation)
                    rows.append({"margin": margin, "n_customers": summary["eligible"],
                                 "expected_retained": summary["expected_retained"],
                                 "n_intervened": summary["selected"], "total_cost": summary["cost"],
                                 "total_benefit": summary["benefit"], "total_net_value": summary["net"],
                                 **{f"n_{code}": int((allocation["action_code"] == code).sum())
                                    for code in ("A1", "A2", "A3")}})
            return clean({"scope": scope, "budget": self.scenario.budget, "objective": self.scenario.objective,
                          "horizon_months": self.scenario.horizon_months,
                          "current_margin": self.scenario.margin, "version": self.version, "items": rows})

    def check_version(self, version):
        self.calculate()
        if version != self.version:
            raise ValueError("Kịch bản đã thay đổi. Hãy tải lại kết quả trước khi lưu hoặc phê duyệt.")

    def save_campaign(self, name, request_id, version):
        from zoneinfo import ZoneInfo
        with self.lock:
            self.check_version(version)
            for existing in campaigns.list_campaigns(self.repo()):
                if existing.assumptions.get("ui_request_id") == request_id:
                    if existing.assumptions.get("ui_version") != version:
                        raise ValueError("Mã yêu cầu đã được dùng cho kịch bản khác. Hãy tạo yêu cầu mới.")
                    return self.campaign_record(existing)
            _, alloc = self.calculate()
            summary = totals(alloc)
            if not name.strip():
                budget = f"{self.scenario.budget:,.0f}".replace(",", ".")
                name = f"Chiến dịch giữ chân · {budget} USD · {datetime.now(ZoneInfo('Asia/Bangkok')):%d/%m/%Y}"
            saved = campaigns.create_campaign(
                name=name.strip(), dataset_id=self.dataset_name, model_version=self.model_version,
                scoring_run_id=f"scoring-run-{self.model_version}", budget=self.scenario.budget,
                assumptions={"optimization": alloc.attrs["optimization"],
                             "objective": self.scenario.objective,
                             "margin": self.scenario.margin, "horizon_months": self.scenario.horizon_months,
                             "actions": [a.code for a in self.scenario.configured_actions()],
                             "action_parameters": self.scenario.model_dump()["actions"],
                             "approved_customer_ids": [cid for cid, approval in self._approvals.items()
                                                       if approval["version"] == self.version],
                             "ui_request_id": request_id, "ui_version": version},
                results={"summary": {"total_cost": summary["cost"], "total_benefit": summary["benefit"],
                                     "total_net_value": summary["net"], "n_intervened": summary["selected"], "expected_retained": summary["expected_retained"], "n_total": len(alloc)},
                         "allocations": clean(alloc.to_dict("records"))},
                status=CampaignStatus.SIMULATED, repository=self.repo(),
            )
            return self.campaign_record(saved)

    @staticmethod
    def campaign_record(campaign):
        return clean({"id": campaign.campaign_id, "name": campaign.name, "status": campaign.status.value,
                      "budget": campaign.budget, "created_at": campaign.created_at,
                      "dataset": campaign.dataset_id, "model_version": campaign.model_version,
                      "objective": campaign.assumptions.get("objective", "profit"),
                      "assumptions": {
                          "margin": campaign.assumptions.get("margin"),
                          "horizon_months": campaign.assumptions.get("horizon_months"),
                          "approved_count": len(campaign.assumptions.get("approved_customer_ids", [])),
                      },
                      "summary": campaign.results.get("summary", {})})

    def campaign_page(self, campaign_id, page=1, page_size=10):
        campaign = campaigns.get_campaign(campaign_id, self.repo())
        frame = campaigns.export_campaign_dataframe(campaign_id, self.repo())
        frame = frame[frame["action_code"] != "A0"]
        package_counts = {code: int((frame["action_code"] == code).sum()) for code in ("A1", "A2", "A3")}
        approved_ids = set(campaign.assumptions.get("approved_customer_ids", []))
        pages = max(1, math.ceil(len(frame) / page_size))
        page = min(max(1, page), pages)
        items = records(frame.iloc[(page-1)*page_size:page*page_size])
        for item in items:
            item["approved"] = item.get("customer_id") in approved_ids
        return {**self.campaign_record(campaign), "items": items,
                "package_counts": package_counts,
                "page": page, "pages": pages, "total": len(frame)}

    def export_customers(self, **filters):
        frame = self.filtered_customers(**filters).copy()
        frame["optimization_objective"] = self.scenario.objective if filters.get("scope", "budgeted") == "budgeted" else "profit"
        frame["expected_retained"] = frame["churn_prob"] - frame["churn_prob_after"]
        lookup = self.customers.set_index("customerID")
        frame["kenh_cham_soc"] = [service_channel_for_customer(r.action_code, r.churn_prob) for r in frame.itertuples()]
        frame["dich_vu_mo_rong_goi_y"] = [summarize_extended_services(lookup.loc[c].to_dict()) for c in frame["customerID"]]
        columns = ["rank", "customerID", "action_code", "action_name", "churn_prob", "proxy_value", "cost", "benefit", "net_value", "breakeven_prob", "churn_prob_after", "kenh_cham_soc", "dich_vu_mo_rong_goi_y"]
        return frame[columns + ["optimization_objective", "expected_retained"]].to_csv(index=False)

    def compare_objectives(self):
        """Read-only, same inputs; comparing never approves or persists either plan."""
        with self.lock:
            _, current = self.calculate()
            if self._comparison is None:
                other_mode = "retention" if self.scenario.objective == "profit" else "profit"
                other = select_actions_under_budget(
                    self.customers, self.predictions, self.scenario.budget,
                    self.scenario.configured_actions(), self.scenario.margin,
                    self.scenario.horizon_months, objective=other_mode)
                frames = {self.scenario.objective: current, other_mode: other}
                self._comparison = clean({"version": self.version, "active": self.scenario.objective,
                    "budget": self.scenario.budget, "items": [
                        {"objective": mode, **totals(frames[mode]),
                         "optimization": frames[mode].attrs["optimization"],
                         "breakdown": self.breakdown(frames[mode])}
                        for mode in ("profit", "retention")]})
            return self._comparison
