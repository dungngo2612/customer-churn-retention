"""Original presentation layer inspired by the Frappe Books desktop layout.

No Frappe implementation code or assets are included in this module.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

PAGES = {
    "Tổng quan": ("dashboard", "Tổng quan kinh tế", "Theo dõi giá trị giữ chân và hiệu quả của các phương án can thiệp."),
    "Phân tích rời bỏ": ("monitoring", "Phân tích rời bỏ", "Hiểu hành vi khách hàng và các yếu tố tác động đến dự đoán."),
    "Khách hàng": ("group", "Hồ sơ khách hàng", "Tìm khách hàng, xem rủi ro và lựa chọn phương án chăm sóc phù hợp."),
    "Ngân sách & chiến dịch": ("account_balance_wallet", "Ngân sách & chiến dịch", "Phân bổ nguồn lực, lưu chiến dịch và xuất danh sách triển khai."),
}

# A locally bundled, independently sourced Inter font keeps Vietnamese available offline.
@lru_cache(maxsize=1)
def _font_css() -> str:
    path = Path(__file__).parent / "assets" / "Inter.ttf"
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "@font-face{font-family:Retention Inter;font-style:normal;font-weight:100 900;"
        "font-display:swap;src:url(data:font/ttf;base64," + encoded + ") format('truetype');}"
    )


CSS = """
:root {
  --ui-ink:#263143; --ui-muted:#657184; --ui-line:#e9ecf0;
  --ui-accent:#3878d4; --ui-blue:#5098ec; --ui-pink:#d3a0b7;
  --ui-canvas:#fff; --ui-sidebar:#fafbfc; --ui-soft:#f3f6fa;
  --ui-positive:#287451; --ui-warning:#956317; --ui-negative:#ad4763;
}
html,body,.stApp {background:var(--ui-canvas);color:var(--ui-ink);}
html,body,.stApp,p,input,textarea,button,select,[data-baseweb="select"] {
  font-family:'Retention Inter','Inter','Segoe UI',Arial,sans-serif;
  font-variant-numeric:tabular-nums;
}
h1,h2,h3,h4,h5,h6 {font-family:'Retention Inter','Inter','Segoe UI',sans-serif;letter-spacing:-.025em;color:var(--ui-ink);}
header[data-testid="stHeader"] {background:#ffffffed;border-bottom:1px solid var(--ui-line);}
[data-testid="stMainBlockContainer"] {max-width:1600px;padding:4.5rem 2.2rem 3rem;}
[data-testid="stVerticalBlock"] {gap:1.15rem;}
[data-testid="stSidebar"] {background:var(--ui-sidebar);border-right:1px solid var(--ui-line);min-width:248px;max-width:280px;}
[data-testid="stSidebarContent"] {padding-top:.35rem;}
[data-testid="stSidebarUserContent"] {padding:1.1rem 1rem 1.5rem;}
[data-testid="stSidebar"] h3 {font-size:.9rem;font-weight:600;margin:0;padding:.1rem 0 .35rem;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {font-size:.73rem;color:var(--ui-muted);}
.sidebar-brand {display:flex;gap:11px;align-items:center;padding:0 7px 23px;}
.brand-mark {display:grid;place-items:center;width:34px;height:34px;border-radius:9px;background:#eaf2ff;color:var(--ui-accent);flex-shrink:0;}
.brand-bars {height:20px;display:flex;align-items:flex-end;gap:3px;}
.brand-bars b {display:block;width:3px;border-radius:2px;background:currentColor;}
.brand-bars b:nth-child(1) {height:11px;}.brand-bars b:nth-child(2) {height:19px;}.brand-bars b:nth-child(3) {height:14px;}
.brand-name {font-size:18px;font-weight:650;letter-spacing:-.04em;}
.brand-detail {font-size:10px;letter-spacing:.07em;text-transform:uppercase;color:var(--ui-muted);margin-top:4px;}
.nav-section {font-size:10px;font-weight:600;letter-spacing:.10em;color:#737e8e;margin:8px 8px 0;}
.st-key-workspace_nav [role="radiogroup"] {gap:5px;}
.st-key-workspace_nav [role="radiogroup"] label {width:100%;box-sizing:border-box;margin:0;min-height:43px;padding:9px 10px;border-radius:6px;color:#535e6f;border:1px solid transparent;cursor:pointer;}
.st-key-workspace_nav [role="radiogroup"] label>div>div:not([data-testid="stMarkdownContainer"]) {display:none;}
.st-key-workspace_nav [role="radiogroup"] label p {font-size:13px;font-weight:500;}
.st-key-workspace_nav [role="radiogroup"] label:hover {background:#edf0f5;}
.st-key-workspace_nav [role="radiogroup"] label:has(input:checked) {background:#eaf1fb;color:#2864b7;border-color:#dfe9f9;}
.st-key-workspace_nav [role="radiogroup"] label:has(input:focus-visible) {outline:2px solid var(--ui-accent);outline-offset:2px;}
.sidebar-dataset {border-top:1px solid var(--ui-line);margin-top:18px;padding:15px 8px 0;line-height:1.7;font-size:11px;color:var(--ui-muted);overflow-wrap:anywhere;}
.sidebar-dataset strong {color:var(--ui-ink);font-weight:550;display:block;}
.workspace-header {display:flex;align-items:flex-start;justify-content:space-between;gap:20px;padding:2px 0 23px;border-bottom:1px solid var(--ui-line);margin-bottom:0;}
.workspace-breadcrumb {font-size:11px;color:var(--ui-muted);margin:0 0 11px;display:flex;gap:8px;align-items:center;}
.workspace-breadcrumb span {color:#b4bcc8;}
.workspace-header h1 {font-size:25px;font-weight:620;line-height:1.35;margin:0 0 6px;}
.workspace-header p {font-size:12px;color:var(--ui-muted);margin:0;line-height:1.65;}
.workspace-status {display:flex;align-items:center;gap:7px;font-size:11px;color:#47634f;background:#f2f8f3;border:1px solid #e1eee4;padding:7px 10px;border-radius:5px;white-space:nowrap;margin-top:30px;}
.workspace-status i {height:6px;width:6px;background:#579268;border-radius:100%;}
.workspace-context {display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:11px;color:var(--ui-muted);margin:-3px 0 2px;}
.workspace-context span {display:inline-flex;align-items:center;border:1px solid var(--ui-line);background:#fbfcfd;padding:5px 9px;border-radius:5px;}
.kpi-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;border:1px solid var(--ui-line);border-radius:8px;overflow:hidden;margin:0 0 7px;}
.modern-card {padding:21px 20px;background:#fff;min-width:0;border-right:1px solid var(--ui-line);}
.modern-card:last-child {border-right:0;}
.card-label {display:flex;align-items:center;justify-content:space-between;gap:8px;color:var(--ui-muted);font-size:11px;font-weight:500;}
.card-icon-wrap {display:flex;align-items:center;justify-content:center;background:transparent!important;color:#8b98ac!important;width:21px;height:21px;}
.card-icon-wrap svg {width:16px;height:16px;stroke-width:1.6;}
.card-value {font-family:inherit!important;font-size:27px;line-height:1.25;font-weight:600;letter-spacing:-.045em;color:var(--ui-ink);margin:13px 0 14px;overflow-wrap:anywhere;}
.card-footer {display:flex;gap:5px;flex-wrap:wrap;align-items:center;justify-content:space-between;color:var(--ui-muted);font-size:10px;line-height:1.6;}
.kpi-progress-track {height:3px;background:#f0f3f7;border-radius:4px;overflow:hidden;margin:0 0 10px;}
.kpi-progress-fill {height:100%;border-radius:4px;opacity:.7;}
.panel-title {display:flex;align-items:center;justify-content:space-between;gap:15px;font-size:13px;font-weight:600;line-height:1.55;color:var(--ui-ink);margin-bottom:18px;}
.panel-title>span:first-child {min-width:0;}
.panel-tag {font-size:9px;font-weight:500;color:var(--ui-muted);white-space:nowrap;background:#f6f8fa;border:1px solid #edf0f3;border-radius:4px;padding:3px 6px;letter-spacing:0;flex-shrink:0;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--ui-line)!important;border-radius:8px!important;background:white;box-shadow:none!important;}
[data-testid="stVerticalBlockBorderWrapper"]>[data-testid="stVerticalBlock"] {padding:4px;}
.stripe-table-wrap {overflow-x:auto;border:1px solid var(--ui-line);border-radius:6px;margin:8px 0;max-width:100%;}
.stripe-table {width:100%;border-collapse:collapse;font-size:11px;line-height:1.65;color:var(--ui-ink);}
.stripe-table th {text-align:left;background:#f9fafc;color:var(--ui-muted);font-weight:500;padding:11px 12px;border-bottom:1px solid var(--ui-line);white-space:nowrap;font-size:10px;}
.stripe-table td {padding:13px 12px;border-bottom:1px solid #f0f2f5;vertical-align:middle;}
.stripe-table tbody tr:last-child td {border-bottom:0;}
.stripe-table tbody tr:hover {background:#f9fbfe;}
.stripe-table .num {text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;font-family:inherit!important;}
.badge-indigo,.badge-slate,.badge-emerald,.badge-amber,.badge-rose {display:inline-flex;align-items:center;gap:4px;vertical-align:middle;border-radius:4px;padding:3px 6px;font-size:10px;line-height:1.5;font-weight:500;white-space:normal;}
.badge-indigo {background:#edf3fd;color:#3665a8;}
.badge-slate {background:#f0f2f5;color:#5b6675;}
.badge-emerald {background:#eef7f1;color:#2a714b;}
.badge-amber {background:#fcf6e9;color:#8a641d;}
.badge-rose {background:#faedf2;color:#a14767;}
.badge-indigo svg,.badge-emerald svg {width:12px;height:12px;}
.profile-box {background:#fafbfc;border:1px solid var(--ui-line);padding:18px;border-radius:6px;}
.profile-item {display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:9px 0;border-bottom:1px solid var(--ui-line);font-size:11px;}
.profile-item:last-child {border-bottom:0;}
.profile-key {color:var(--ui-muted);}
.profile-val {color:var(--ui-ink);font-weight:550;text-align:right;overflow-wrap:anywhere;}
.recommend-box {background:#f4f8ff;border:1px solid #dde8f7;padding:18px;border-radius:6px;}
.recommend-title {font-size:14px;font-weight:600;color:#3767aa;margin-bottom:10px;}
.risk-cell-wrap {display:flex;gap:8px;align-items:center;}
.risk-bar-bg {height:4px;background:#edf0f5;min-width:45px;flex:1;border-radius:5px;overflow:hidden;}
.risk-bar-fill {height:100%;border-radius:5px;opacity:.7;}
.stButton button,.stDownloadButton button {border-radius:6px!important;box-shadow:none!important;font-weight:500!important;min-height:38px;font-size:12px!important;}
.stButton button[kind="primary"] {background:#3676d3!important;color:white!important;border:1px solid #3676d3!important;}
.stButton button[kind="primary"]:hover {background:#2865ba!important;}
.stDownloadButton button {background:white!important;border:1px solid #dce2ea!important;color:#45556d!important;}
[data-testid="stWidgetLabel"] p {font-size:12px;line-height:1.6;}
[data-testid="stCaptionContainer"] p {color:var(--ui-muted);font-size:11px;line-height:1.7;}
[data-testid="stExpander"] {border-color:var(--ui-line);border-radius:6px;}
[data-testid="stExpander"] summary p {font-size:12px;}
.st-key-economics_settings [data-testid="stVerticalBlock"] {gap:.9rem;}
:focus-visible {outline:2px solid #377cd9!important;outline-offset:3px;}
hr {border-color:var(--ui-line);}
@media(max-width:1150px) {
  [data-testid="stMainBlockContainer"] {padding:4.5rem 1.3rem 2rem;}
  .kpi-grid {grid-template-columns:repeat(2,minmax(0,1fr));}
  .modern-card:nth-child(2) {border-right:0;}
  .modern-card:nth-child(-n+2) {border-bottom:1px solid var(--ui-line);}
  .panel-title {flex-wrap:wrap;gap:6px;}
}
@media(max-width:640px) {
  [data-testid="stMainBlockContainer"] {padding:4.5rem 1rem 2rem;}
  .workspace-header {flex-direction:column;gap:12px;}
  .workspace-header h1 {font-size:23px;}
  .workspace-status {margin-top:0;}
  .modern-card {padding:16px 12px;}
  .card-value {font-size:24px;}
  .card-footer {align-items:flex-start;flex-direction:column;}
  .panel-tag {white-space:normal;}
}
@media(prefers-reduced-motion:reduce) {*,*::before,*::after {animation:none!important;transition:none!important;scroll-behavior:auto!important;}}
"""


def apply_theme() -> None:
    st.html("<style>" + _font_css() + CSS + "</style>")


def sidebar_navigation() -> str:
    with st.sidebar:
        st.html('''<div class="sidebar-brand"><div class="brand-mark" aria-hidden="true"><span class="brand-bars"><b></b><b></b><b></b></span></div><div><div class="brand-name">Giữ chân</div><div class="brand-detail">Khách hàng</div></div></div><div class="nav-section">KHÔNG GIAN LÀM VIỆC</div>''')
        page = st.radio(
            "Điều hướng", list(PAGES), key="workspace_nav", label_visibility="collapsed",
            format_func=lambda name: f":material/{PAGES[name][0]}:　{name}",
        )
        st.html('<div class="nav-section">THIẾT LẬP CHUNG</div>')
    # Keep inactive page values alive without assigning active widgets twice.
    page_keys = {
        "Khách hàng": ("customer_search", "customer_action", "customer_risk", "customer_contract", "customer_selected"),
        "Ngân sách & chiến dịch": ("e2e_budget_slider", "e2e_camp_name_input", "e2e_camp_ds_ref", "campaign_selected"),
    }
    for owner, keys in page_keys.items():
        if owner != page:
            for key in keys:
                if key in st.session_state:
                    st.session_state[key] = st.session_state[key]
    return page


def render_header(page: str, count: int, margin: float, horizon: int, predictor: str) -> None:
    _, title, description = PAGES[page]
    model = "CatBoost" if "CatBoost" in predictor else "Mô phỏng"
    st.html(
        '<header class="workspace-header"><div>'
        '<div class="workspace-breadcrumb">Không gian làm việc <span>/</span>' + escape(page) + '</div>'
        '<h1>' + escape(title) + '</h1><p>' + escape(description) + '</p></div>'
        '<div class="workspace-status"><i aria-hidden="true"></i>' + model + ' · Đang hoạt động</div></header>'
        f'<div class="workspace-context"><span>{count:,} khách hàng</span>'
        f'<span>Biên lợi nhuận {margin:.0%}</span><span>Kỳ hạn {horizon} tháng</span>'
        '<span>Giá trị tiền tệ: USD</span></div>'
    )


def style_figure(figure: go.Figure) -> go.Figure:
    """Change presentation only, retaining all trace values and chart semantics."""
    figure.update_layout(
        font={"family": "Retention Inter, Inter, Segoe UI, sans-serif", "size": 11, "color": "#536174"},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        colorway=["#5098ec", "#d3a0b7", "#76b5ac", "#b5bfd1"],
        hoverlabel={"bgcolor": "white", "font_size": 12, "font_family": "Retention Inter, Segoe UI"},
    )
    figure.update_xaxes(gridcolor="#f0f2f6", linecolor="#e9ecf0", tickfont_size=10, title_font_size=11)
    figure.update_yaxes(gridcolor="#f0f2f6", linecolor="#e9ecf0", tickfont_size=10, title_font_size=11)
    return figure
