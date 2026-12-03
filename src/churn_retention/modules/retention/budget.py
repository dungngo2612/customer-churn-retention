"""Budget allocation by binary ILP (SciPy/HiGHS); brute force is a small-case oracle."""
from __future__ import annotations

import itertools
import math
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from churn_retention.modules.retention.use_cases import (
    ActionConfig, ValidationError, evaluate_actions,
)

ALLOCATION_VERSION = "ilp-highs-v2"
BUDGET_COLUMNS = ["rank", "customerID", "action_code", "action_name", "churn_prob",
                  "proxy_value", "cost", "benefit", "net_value", "breakeven_prob",
                  "churn_prob_after", "efficiency_ratio"]


def select_actions_under_budget(
    customers: pd.DataFrame, predictions: pd.DataFrame, budget: float,
    actions: Optional[Sequence[ActionConfig]] = None,
    margin: float = .50, horizon_months: int = 12,
    *, time_limit: float = 30.0, objective: str = "profit",
) -> pd.DataFrame:
    """Optimize net value or expected incremental retained customers with binary choices.

    Only a solver-certified optimum is returned (within floating-point tolerances).
    On timeout/failure no provisional plan is published. No heuristic fallback.
    Costs retain their original precision; displayed rounding is not optimization.
    Retention mode admits individually negative packages but enforces total net >= 0.
    """
    if objective not in {"profit", "retention"}:
        raise ValidationError("Mục tiêu phải là profit hoặc retention.")
    if not math.isfinite(budget) or budget < 0:
        raise ValidationError("Ngân sách phải hữu hạn và không âm.")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValidationError("Thời gian giải phải hữu hạn và dương.")
    started = time.perf_counter()
    # Retention adds a portfolio profitability constraint; certify a small gap
    # instead of spending minutes proving insignificant fractions of one customer.
    allowed_gap = 0.001 if objective == "retention" else 0.0
    options = evaluate_actions(customers, predictions, actions, margin, horizon_months)
    if options.empty:
        empty_frame = pd.DataFrame(columns=BUDGET_COLUMNS)
        empty_frame.attrs["optimization"] = {
            "algorithm": ALLOCATION_VERSION, "solver": "SciPy / HiGHS",
            "status": "optimal", "mip_gap": 0.0, "nodes": 0,
            "seconds": round(time.perf_counter()-started, 4),
            "objective": 0.0, "objective_mode": objective,
        }
        return empty_frame
    baseline = options.loc[options["is_no_action"].eq(True)].copy()
    gains = options["churn_prob"] - options["churn_prob_after"]
    admissible = options["net_value"] > 0 if objective == "profit" else gains > 0
    cand = options.loc[options["is_no_action"].eq(False) & admissible].copy()
    cand = cand.sort_values(["customerID", "action_code"]).reset_index(drop=True)
    chosen = cand.iloc[:0]
    gap = 0.0
    nodes = 0
    if not cand.empty:
        costs = cand["cost"].to_numpy(dtype=float)
        net = cand["net_value"].to_numpy(dtype=float)
        values = net if objective == "profit" else (cand["churn_prob"] - cand["churn_prob_after"]).to_numpy(dtype=float)
        if not np.isfinite(costs).all() or not np.isfinite(values).all() or not np.isfinite(net).all():
            raise ValidationError("Chi phí hoặc giá trị kỳ vọng không hữu hạn.")
        groups, ids = pd.factorize(cand["customerID"], sort=True)
        n = len(cand)
        # Row 0: total expected cost; other rows: at most one package per customer.
        # Extra row enforces total net value >= 0 in retention mode.
        matrix = coo_matrix((np.concatenate([costs, np.ones(n), net]),
                            (np.concatenate([np.zeros(n, dtype=int), groups + 1,
                                             np.full(n, len(ids)+1)]),
                             np.tile(np.arange(n), 3))),
                            shape=(len(ids) + 2, n)).tocsc()
        lower = np.r_[np.full(len(ids)+1, -np.inf), 0.0]
        upper = np.r_[budget, np.ones(len(ids)), np.inf]
        result = milp(c=-values, integrality=np.ones(n), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={"time_limit": time_limit, "mip_rel_gap": allowed_gap})
        if result.status != 0 or not result.success or result.x is None:
            raise ValidationError("ILP chưa chứng nhận được nghiệm tối ưu (hết thời gian hoặc lỗi bộ giải). "
                                  "Chưa áp dụng kế hoạch mới. Hãy thử lại hoặc giảm số hồ sơ.")
        x = np.asarray(result.x, dtype=float)
        if (x.shape != (n,) or not np.isfinite(x).all() or np.any(np.abs(x - np.rint(x)) > 1e-6)
                or np.any(x < -1e-6) or np.any(x > 1+1e-6)):
            raise ValidationError("ILP trả về lựa chọn không hợp lệ; chưa áp dụng kế hoạch.")
        chosen = cand.loc[x > .5].copy()
        gap = float(getattr(result, "mip_gap", 0) or 0)
        nodes = int(getattr(result, "mip_node_count", 0) or 0)
        if not math.isfinite(gap) or gap > allowed_gap + 1e-9:
            raise ValidationError("ILP chưa đóng khoảng cách tối ưu; chưa áp dụng kế hoạch.")
        if chosen["customerID"].duplicated().any() or float(chosen["cost"].sum()) > budget + 1e-7:
            raise ValidationError("Nghiệm ILP vi phạm ngân sách hoặc chọn trùng khách; chưa áp dụng kế hoạch.")
        if float(chosen["net_value"].sum()) < -1e-7:
            raise ValidationError("Nghiệm ILP làm tổng giá trị ròng âm; chưa áp dụng kế hoạch.")
        if result.fun is None or not np.isclose(-result.fun, values[x > .5].sum(), rtol=1e-8, atol=1e-7):
            raise ValidationError("Giá trị mục tiêu ILP không khớp phân bổ; chưa áp dụng kế hoạch.")
    result_frame = pd.concat([chosen, baseline[~baseline["customerID"].isin(chosen["customerID"])]], ignore_index=True)
    # Ratio is informational only; allocation is determined by the ILP objective.
    result_frame["efficiency_ratio"] = [
        (float("inf") if c == 0 and v > 0 else v/c if c > 0 else 0.0)
        for c, v in zip(result_frame["cost"], result_frame["net_value"])]
    result_frame = result_frame.sort_values(["is_no_action", "net_value", "customerID"],
                                           ascending=[True, False, True]).reset_index(drop=True)
    result_frame["rank"] = range(1, len(result_frame)+1)
    result_frame = result_frame[BUDGET_COLUMNS]
    result_frame.attrs["optimization"] = {
        "algorithm": ALLOCATION_VERSION, "solver": "SciPy / HiGHS",
        "status": "optimal" if gap <= 1e-9 else "within_gap", "mip_gap": gap, "gap_limit": allowed_gap, "nodes": nodes,
        "seconds": round(time.perf_counter()-started, 4),
        "objective_mode": objective,
        "objective": float(result_frame["net_value"].sum()) if objective == "profit" else
                     float((result_frame["churn_prob"] - result_frame["churn_prob_after"]).sum()),
    }
    return result_frame


def solve_optimal_budget_brute_force(
    customers: pd.DataFrame,
    predictions: pd.DataFrame,
    budget: float,
    actions: Optional[Sequence[ActionConfig]] = None,
    margin: float = 0.50,
    horizon_months: int = 12,
) -> Tuple[pd.DataFrame, float]:
    """Tìm nghiệm tối ưu toàn cục bằng duyệt vét cạn (Brute-Force) cho tập mẫu nhỏ (<= 10 khách).

    Lưu ý: Không dùng cho dữ liệu lớn vì độ phức tạp hàm mũ O(K^N).
    """
    if budget < 0:
        raise ValidationError(f"Ngân sách (budget) không được âm, nhận {budget}")

    options = evaluate_actions(customers, predictions, actions, margin, horizon_months)
    if options.empty:
        return pd.DataFrame(columns=BUDGET_COLUMNS), 0.0

    cids = sorted(options["customerID"].unique())
    if len(cids) > 12:
        raise ValueError(
            f"Brute-force chỉ dùng để đối chiếu trên tập nhỏ (<= 12 khách), nhận {len(cids)} khách"
        )

    # Mỗi khách có danh sách lựa chọn: A0 (bắt buộc) và các hành động có net_value > 0
    choices_per_cid: List[List[dict]] = []
    for cid in cids:
        c_opts = options[options["customerID"] == cid]
        a0_row = c_opts[c_opts["is_no_action"]].iloc[0].to_dict()
        a0_row["efficiency_ratio"] = 0.0
        pos_opts = c_opts[(~c_opts["is_no_action"]) & (c_opts["net_value"] > 0)].copy()

        pos_rows = []
        for _, r in pos_opts.iterrows():
            d = r.to_dict()
            cost = float(d["cost"])
            d["efficiency_ratio"] = float("inf") if cost <= 0 else round(float(d["net_value"]) / cost, 6)
            pos_rows.append(d)

        choices_per_cid.append([a0_row] + pos_rows)

    best_net_value = -1.0
    best_combo: Optional[Tuple[dict, ...]] = None

    for combo in itertools.product(*choices_per_cid):
        total_cost = sum(r["cost"] for r in combo)
        if total_cost <= budget + 1e-9:
            total_nv = sum(r["net_value"] for r in combo)
            if total_nv > best_net_value:
                best_net_value = total_nv
                best_combo = combo

    if best_combo is None:
        return pd.DataFrame(columns=BUDGET_COLUMNS), 0.0

    df_opt = pd.DataFrame(list(best_combo))
    df_opt = df_opt.sort_values(
        by=["is_no_action", "efficiency_ratio", "net_value", "customerID"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    df_opt["rank"] = range(1, len(df_opt) + 1)
    return df_opt[BUDGET_COLUMNS], round(best_net_value, 4)


def compute_optimality_gap(candidate_net_value: float, optimal_net_value: float) -> float:
    """Tính Khoảng cách tối ưu (Optimality Gap).

    Gap = (ΔEV_opt - ΔEV_candidate) / ΔEV_opt nếu ΔEV_opt > 0, ngược lại trả về 0.0.
    """
    if optimal_net_value <= 1e-9:
        return 0.0
    return max(0.0, round((optimal_net_value - candidate_net_value) / optimal_net_value, 4))


def compare_ilp_vs_optimal(
    customers: pd.DataFrame,
    predictions: pd.DataFrame,
    budget: float,
    actions: Optional[Sequence[ActionConfig]] = None,
    margin: float = 0.50,
    horizon_months: int = 12,
) -> dict:
    """Đối chiếu nghiệm ILP với Nghiệm tối ưu toàn cục trên tập khách hàng nhỏ."""
    ilp_df = select_actions_under_budget(
        customers, predictions, budget, actions, margin, horizon_months
    )
    opt_df, opt_nv = solve_optimal_budget_brute_force(
        customers, predictions, budget, actions, margin, horizon_months
    )

    ilp_nv = float(ilp_df["net_value"].sum()) if not ilp_df.empty else 0.0
    ilp_cost = float(ilp_df["cost"].sum()) if not ilp_df.empty else 0.0
    opt_cost = float(opt_df["cost"].sum()) if not opt_df.empty else 0.0

    gap = compute_optimality_gap(ilp_nv, opt_nv)

    return {
        "budget": budget,
        "n_customers": len(customers),
        "ilp_net_value": round(ilp_nv, 4),
        "ilp_cost": round(ilp_cost, 2),
        "optimal_net_value": round(opt_nv, 4),
        "optimal_cost": round(opt_cost, 2),
        "optimality_gap": gap,
        "is_optimal": abs(opt_nv - ilp_nv) < 1e-4,
    }
