"""DebtGuard AI – Web MVP 1 trang (Streamlit).
Chạy local:  streamlit run app.py
"""
import json
import time
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from debtguard_core import (AGE_GROUPS, LEVELS, SAMPLE_PROFILES, build_ics, combine, compute_ratios,
                            fmt_tr, google_calendar_url, ml_level, next_due_date, recommend_cut,
                            rule_layer)

BASE = Path(__file__).parent
COLORS = {0: "#1a9850", 1: "#f2b705", 2: "#d73027"}
ICONS = {0: "🟢", 1: "🟡", 2: "🔴"}
LEVEL_TEXT = {0: "An toàn – tiếp tục duy trì kỷ luật tài chính",
              1: "Cần chú ý – dòng tiền mỏng hoặc nợ ở mức cao",
              2: "Nguy cơ cao – có thể không đủ khả năng thanh toán"}

st.set_page_config(page_title="DebtGuard AI", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_artifacts():
    models = joblib.load(BASE / "model.pkl")
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(models["base"])
    return models, cfg, explainer


models, cfg, explainer = load_artifacts()
FEATS = cfg["features"]
MED = cfg["trung_vi"]
CAPS = cfg["nguong_cat_ngoai_lai_p99"]


def predict(dti, tre_han, tuoi, phu_thuoc, util):
    row = {"dti": dti, "so_lan_tre_han": tre_han,
           "tuoi": tuoi if tuoi is not None else MED["tuoi"],
           "so_nguoi_phu_thuoc": phu_thuoc if phu_thuoc is not None else MED["so_nguoi_phu_thuoc"],
           "ty_le_han_muc_the": util if util is not None else MED["ty_le_han_muc_the"]}
    x = pd.DataFrame([row])[FEATS]
    for c, v in CAPS.items():
        x[c] = x[c].clip(upper=v)
    p = float(models["calibrated"].predict_proba(x)[0, 1])
    p_lr = float(models["logreg"].predict_proba(x)[0, 1])
    return p, p_lr, x


def run_both_layers(thu_nhap, chi_tieu, tra_no_nh, tra_gop, extra):
    r = compute_ratios(thu_nhap, chi_tieu, tra_no_nh, tra_gop)
    p, p_lr, x = predict(r.dti, extra["tre_han"], extra["tuoi"], extra["phu_thuoc"], extra["util"])
    ml_lv = ml_level(p, cfg["nguong_ml"])
    rules = rule_layer(r, cfg["nguong_luat"])
    final, source, reason = combine(ml_lv, rules, p)
    return dict(r=r, p=p, p_lr=p_lr, x=x, ml_lv=ml_lv, rules=rules, final=final, source=source, reason=reason)


# ---------------- Trạng thái & hồ sơ mẫu ----------------
DEFAULTS = dict(thu_nhap=15.0, chi_tieu=9.0, tra_no_nh=4.0, tra_gop=2.0, tre_han=0)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("analyzed", False)
for k, v in dict(age_group="Không rõ", phu_thuoc=None, util_pct=None, cut=0.0, cut_debt=0.0).items():
    st.session_state.setdefault(k, v)


def load_sample(name):
    for k, v in SAMPLE_PROFILES[name].items():
        st.session_state[k] = v
    st.session_state["age_group"] = "Không rõ"
    st.session_state["phu_thuoc"] = None
    st.session_state["util_pct"] = None
    st.session_state["cut"] = 0.0
    st.session_state["cut_debt"] = 0.0
    st.session_state["analyzed"] = True
    st.session_state["sample_name"] = name


# Mở thẳng hồ sơ mẫu qua đường dẫn, ví dụ ?hoso=15tr (tiện khi demo)
_QP = {"an-toan": "An toàn", "trung-binh": "Trung bình", "15tr": "Hồ sơ 15 triệu"}
if "qp_loaded" not in st.session_state:
    st.session_state["qp_loaded"] = True
    if st.query_params.get("hoso") in _QP:
        load_sample(_QP[st.query_params["hoso"]])

# ---------------- Thanh bên ----------------
with st.sidebar:
    st.markdown("### 🛡️ DebtGuard AI")
    st.caption(f"Phiên bản mô hình: **{cfg['phien_ban_mo_hinh']}** (huấn luyện {cfg['ngay_huan_luyen']})")
    t = cfg["test"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC (Test)", f"{t['ROC_AUC']:.3f}")
    c2.metric("Recall @ ngưỡng Vàng", f"{t['Recall_t1']:.1%}")
    c1.metric("PR-AUC (Test)", f"{t['PR_AUC']:.3f}")
    c2.metric("Brier score", f"{t['Brier']:.4f}")
    d = cfg["du_lieu"]
    st.markdown(
        f"**Dữ liệu:** {d['nguon']}, {str(f"{d['so_dong_sau_lam_sach']:,}").replace(",", ".")} hồ sơ sau làm sạch "
        + f"(tỷ lệ vỡ nợ {d['ty_le_vo_no_sau_lam_sach']:.1%}); {d['chia']}."
    )
    st.markdown(
        f"**Ngưỡng ML (chọn trên Validation):** Vàng ≥ {cfg['nguong_ml']['t1_vang']:.1%}, "
        f"Đỏ ≥ {cfg['nguong_ml']['t2_do']:.1%}"
    )
    st.markdown("**Đánh giá 2 lớp:** Lớp 1 – mô hình ML (DTI, trễ hạn, thông tin tùy chọn); "
                "Lớp 2 – luật tài chính (dòng tiền dư, DTI). Mức cuối = mức cao hơn của 2 lớp.")
    st.warning("Giới hạn: mô hình huấn luyện trên dữ liệu Mỹ, chưa kiểm thử trên dữ liệu Việt Nam; "
               "DebtRatio gốc không trùng hoàn toàn với DTI.")

# ---------------- Tiêu đề ----------------
st.title("🛡️ DebtGuard AI")
st.markdown("##### Dự đoán nguy cơ mất khả năng thanh toán và cảnh báo sớm cho cá nhân")

# ================= KHỐI 1: NHẬP HỒ SƠ =================
st.subheader("① Nhập hồ sơ (ẩn danh)")
b1, b2, b3 = st.columns(3)
b1.button("🟢 Hồ sơ An toàn", width="stretch", on_click=load_sample, args=("An toàn",))
b2.button("🟡 Hồ sơ Trung bình", width="stretch", on_click=load_sample, args=("Trung bình",))
b3.button("🔴 Hồ sơ 15 triệu", width="stretch", on_click=load_sample, args=("Hồ sơ 15 triệu",))

with st.form("input_form"):
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.number_input("Thu nhập (triệu/tháng)", min_value=0.0, max_value=10000.0, step=0.5, key="thu_nhap")
    f2.number_input("Chi tiêu sinh hoạt (triệu/tháng)", min_value=0.0, max_value=10000.0, step=0.5,
                    key="chi_tieu", help="KHÔNG gồm các khoản trả nợ")
    f3.number_input("Trả nợ ngân hàng (triệu/tháng)", min_value=0.0, max_value=10000.0, step=0.5, key="tra_no_nh")
    f4.number_input("Trả góp (triệu/tháng)", min_value=0.0, max_value=10000.0, step=0.5, key="tra_gop")
    f5.number_input("Số lần trễ hạn ≥ 30 ngày (24 tháng gần nhất)", min_value=0, max_value=50, step=1, key="tre_han")
    with st.expander("Thông tin thêm (tùy chọn – để trống sẽ dùng giá trị trung vị của dữ liệu)"):
        o1, o2, o3 = st.columns(3)
        o1.selectbox("Nhóm tuổi", list(AGE_GROUPS.keys()), key="age_group")
        o2.number_input("Số người phụ thuộc", min_value=0, max_value=20, step=1, key="phu_thuoc")
        o3.number_input("Tỷ lệ hạn mức thẻ tín dụng đã dùng (%)", min_value=0.0, max_value=150.0, step=5.0,
                        key="util_pct")
    submitted = st.form_submit_button("🔍 Phân tích ngay", type="primary", width="stretch")
    st.caption("🔒 Không thu thập họ tên, CCCD, số tài khoản. Dữ liệu chỉ xử lý trong phiên, không được lưu.")

if submitted:
    st.session_state["analyzed"] = True
    st.session_state["sample_name"] = None
    st.session_state["cut"] = 0.0
    st.session_state["cut_debt"] = 0.0

if not st.session_state["analyzed"]:
    st.info("Chọn một hồ sơ mẫu hoặc nhập số liệu rồi bấm **Phân tích ngay**.")
    st.stop()

S = st.session_state
if S["thu_nhap"] <= 0:
    st.error("Thu nhập phải lớn hơn 0 để tính các chỉ số.")
    st.stop()

extra = dict(tre_han=int(S["tre_han"]), tuoi=AGE_GROUPS[S.get("age_group", "Không rõ")],
             phu_thuoc=S.get("phu_thuoc"),
             util=None if S.get("util_pct") is None else S["util_pct"] / 100)
t0 = time.perf_counter()
res = run_both_layers(S["thu_nhap"], S["chi_tieu"], S["tra_no_nh"], S["tra_gop"], extra)
r = res["r"]

# ================= KHỐI 2: KẾT QUẢ AI =================
st.divider()
st.subheader("② Kết quả đánh giá")
lv = res["final"]
st.markdown(
    f"""<div style="background:{COLORS[lv]};color:{'#222' if lv == 1 else 'white'};padding:18px 24px;
    border-radius:12px;margin-bottom:12px">
    <div style="font-size:30px;font-weight:700">{ICONS[lv]} CẢNH BÁO {LEVELS[lv]}</div>
    <div style="font-size:17px">{LEVEL_TEXT[lv]}</div>
    <div style="font-size:15px;margin-top:6px"><b>Lý do:</b> {res['reason']}</div></div>""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Xác suất vỡ nợ (ML, đã hiệu chỉnh)", f"{res['p']:.1%}",
          help=f"Mức ML: {LEVELS[res['ml_lv']]}. Tỷ lệ vỡ nợ nền của dữ liệu ≈ "
               f"{cfg['du_lieu']['ty_le_vo_no_sau_lam_sach']:.1%}. "
               f"Logistic Regression (đối chiếu): {res['p_lr']:.1%} (chưa hiệu chỉnh).")
k2.metric("DTI (nợ/thu nhập)", f"{r.dti:.0%}")
k3.metric("Tỷ lệ chi tiêu", f"{r.ty_le_chi_tieu:.0%}")
k4.metric("Dòng tiền dư / tháng", fmt_tr(r.du), f"{r.ty_le_du:.0%} thu nhập", delta_color="off")

g1, g2 = st.columns([3, 2])
with g1:
    sv = explainer.shap_values(res["x"])[0]
    xv = res["x"].iloc[0]
    labels = cfg["feature_labels"]
    vals_txt = {"dti": f"{xv['dti']:.0%}", "so_lan_tre_han": f"{int(xv['so_lan_tre_han'])} lần",
                "tuoi": f"{int(xv['tuoi'])}", "so_nguoi_phu_thuoc": f"{int(xv['so_nguoi_phu_thuoc'])}",
                "ty_le_han_muc_the": f"{xv['ty_le_han_muc_the']:.0%}"}
    df_s = pd.DataFrame({"f": [f"{labels[f]} = {vals_txt[f]}" for f in FEATS], "v": sv}).sort_values(
        "v", key=abs)
    fig = go.Figure(go.Bar(
        x=df_s["v"], y=df_s["f"], orientation="h",
        marker_color=["#d73027" if v > 0 else "#1a9850" for v in df_s["v"]],
        text=[f"{v:+.2f}" for v in df_s["v"]], textposition="inside", insidetextanchor="middle", textfont_color="white",
        hovertemplate="%{y}<br>Đóng góp: %{x:+.3f}<extra></extra>"))
    fig.update_layout(title="Yếu tố rủi ro của riêng hồ sơ này (SHAP)", height=320,
                      margin=dict(l=10, r=40, t=50, b=40),
                      xaxis_title="← làm giảm rủi ro   |   làm tăng rủi ro →  (đóng góp log-odds)")
    fig.add_vline(x=0, line_color="#888", line_width=1)
    st.plotly_chart(fig, width="stretch")
    st.caption("Đỏ = làm tăng rủi ro, xanh = làm giảm rủi ro. SHAP thể hiện mức đóng góp vào dự đoán, "
               "không phải quan hệ nhân quả. Các ô để trống dùng giá trị trung vị.")
with g2:
    st.markdown("**Luật tài chính bị kích hoạt (Lớp 2)**")
    if res["rules"].triggered:
        for lvl, txt in res["rules"].triggered:
            st.markdown(f"{ICONS[lvl]} {txt}")
    else:
        st.markdown("🟢 Không có luật nào bị kích hoạt")
    st.markdown(f"**Mức theo mô hình ML (Lớp 1):** {ICONS[res['ml_lv']]} {LEVELS[res['ml_lv']]} "
                f"({res['p']:.1%})")
    st.markdown(f"**Kết luận cuối:** {ICONS[lv]} {LEVELS[lv]} – {res['source']}")
    st.caption(f"⏱️ Thời gian xử lý: {(time.perf_counter() - t0) * 1000:.0f} ms")

# ================= KHỐI 3: HÀNH ĐỘNG =================
st.divider()
st.subheader("③ Khuyến nghị và hành động")
min_cut, rec_cut = recommend_cut(S["thu_nhap"], r.du, cfg["nguong_luat"]["du_toi_thieu_ty_le"])
recs = []
if rec_cut > 0:
    new_du = r.du + rec_cut
    recs.append(f"✂️ **Cắt giảm chi tiêu sinh hoạt {fmt_tr(rec_cut)}/tháng** (tối thiểu {fmt_tr(min_cut)} để dòng tiền "
                f"dư đạt 10% thu nhập). Khi đó dòng tiền dư = **{fmt_tr(new_du)}/tháng** "
                f"(≈{new_du / S['thu_nhap']:.0%} thu nhập, ≈{fmt_tr(new_du * 12)}/năm).")
if r.dti > cfg["nguong_luat"]["dti_do"]:
    target_debt = cfg["nguong_luat"]["dti_vang"] * S["thu_nhap"]
    recs.append(f"🏦 DTI vượt 50%: cân nhắc **giảm hoặc cơ cấu lại khoản trả góp/nợ khoảng "
                f"{fmt_tr(S['tra_no_nh'] + S['tra_gop'] - target_debt)}/tháng** để DTI về dưới 35%; không vay thêm.")
elif r.dti >= cfg["nguong_luat"]["dti_vang"]:
    recs.append("🏦 DTI ở vùng cần chú ý (35–50%): **không mở thêm khoản trả góp mới** cho đến khi DTI < 35%.")
if extra["tre_han"] > 0:
    recs.append("⏰ Đã từng trễ hạn: **đặt lịch nhắc trước hạn 3 ngày** bên dưới để tránh phát sinh lần trễ tiếp theo.")
if not recs:
    recs.append(f"✅ Tài chính lành mạnh. Gợi ý trích **{fmt_tr(max(r.du * 0.5, 0))}/tháng** "
                "(50% dòng tiền dư) vào quỹ dự phòng.")
for t_ in recs:
    st.markdown(t_)

with st.container(border=True):
    st.markdown("**🔁 Mô phỏng “Nếu… thì…”** – kéo thanh trượt, cả 2 lớp chạy lại ngay")
    s1, s2 = st.columns(2)
    max_cut = float(max(S["chi_tieu"], 0.0))
    cut = s1.slider("Cắt chi tiêu X triệu/tháng", 0.0, max(max_cut, 0.5), step=0.5, key="cut")
    max_debt = float(max(S["tra_gop"] + S["tra_no_nh"], 0.0))
    cut_debt = s2.slider("Giảm trả góp/trả nợ Y triệu/tháng", 0.0, max(max_debt, 0.5), step=0.5, key="cut_debt")
    cut = min(cut, S["chi_tieu"])
    cut_debt = min(cut_debt, S["tra_gop"] + S["tra_no_nh"])
    red_gop = min(cut_debt, S["tra_gop"])
    red_nh = cut_debt - red_gop
    sim = run_both_layers(S["thu_nhap"], S["chi_tieu"] - cut, S["tra_no_nh"] - red_nh, S["tra_gop"] - red_gop, extra)
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"<div style='background:{COLORS[sim['final']]};color:{'#222' if sim['final'] == 1 else 'white'};"
                f"padding:10px;border-radius:8px;text-align:center;font-weight:700;font-size:20px'>"
                f"{ICONS[sim['final']]} {LEVELS[sim['final']]}</div>", unsafe_allow_html=True)
    m2.metric("Dòng tiền dư mới", fmt_tr(sim["r"].du),
              None if abs(sim["r"].du - r.du) < 1e-9 else f"{fmt_tr(sim['r'].du - r.du)}")
    d_dti = round((sim["r"].dti - r.dti) * 100)
    d_p = round((sim["p"] - res["p"]) * 100, 1)
    m3.metric("DTI mới", f"{sim['r'].dti:.0%}", None if d_dti == 0 else f"{d_dti:+.0f} điểm %", delta_color="inverse")
    m4.metric("Xác suất ML mới", f"{sim['p']:.1%}", None if d_p == 0 else f"{d_p:+.1f} điểm %",
              delta_color="inverse")
    st.caption("Lưu ý: cắt chi tiêu chỉ thay đổi Lớp 2 (bộ dữ liệu huấn luyện không có biến chi tiêu); "
               "giảm nợ mới làm thay đổi DTI và xác suất của mô hình ML.")

st.markdown("**📅 Nhắc lịch trả nợ**")
cA, cB = st.columns([1, 2])
due_day = cA.number_input("Ngày đến hạn trả nợ hằng tháng", min_value=1, max_value=28, value=15, step=1)
due = next_due_date(int(due_day))
remind = due - timedelta(days=3)
tong_no = S["tra_no_nh"] + S["tra_gop"]
title = "Nhắc trả nợ – DebtGuard AI"
details = (f"Hạn trả nợ ngày {due_day} hằng tháng. Tổng cần trả: {fmt_tr(tong_no)} "
           f"(NH {fmt_tr(S['tra_no_nh'])}, trả góp {fmt_tr(S['tra_gop'])}). "
           f"Mức cảnh báo hiện tại: {LEVELS[lv]}. Kết quả chỉ mang tính tham khảo.")
cB.markdown(f"Hạn gần nhất: **{due:%d/%m/%Y}** → nhắc trước 3 ngày vào **{remind:%d/%m/%Y}**, lặp lại hằng tháng "
            f"trong 12 tháng. Bạn tự lưu vào lịch của mình; DebtGuard không truy cập hay ghi đè lịch cá nhân.")

summary = "\n".join([
    "DEBTGUARD AI – TÓM TẮT ĐÁNH GIÁ (tạo trong phiên, không lưu trên máy chủ)",
    f"Ngày tạo: {date.today():%d/%m/%Y}",
    "",
    f"Thu nhập: {fmt_tr(S['thu_nhap'])} | Chi sinh hoạt: {fmt_tr(S['chi_tieu'])} | "
    f"Trả nợ NH: {fmt_tr(S['tra_no_nh'])} | Trả góp: {fmt_tr(S['tra_gop'])} | Trễ hạn 24 tháng: {extra['tre_han']}",
    f"DTI: {r.dti:.0%} | Tỷ lệ chi tiêu: {r.ty_le_chi_tieu:.0%} | Dòng tiền dư: {fmt_tr(r.du)} ({r.ty_le_du:.0%})",
    f"Xác suất vỡ nợ (ML, đã hiệu chỉnh): {res['p']:.1%} → mức ML: {LEVELS[res['ml_lv']]}",
    "Luật bị kích hoạt: " + ("; ".join(t for _, t in res["rules"].triggered) or "không có"),
    f"KẾT LUẬN: {res['reason']}",
    "",
    "KHUYẾN NGHỊ:",
    *[f"- {t_.replace('**', '')}" for t_ in recs],
    "",
    f"Nhắc lịch: trước hạn 3 ngày, lần gần nhất {remind:%d/%m/%Y}.",
    "",
    "Miễn trừ trách nhiệm: kết quả chỉ mang tính tham khảo, không phải quyết định tín dụng hay tư vấn tài chính.",
])

a1, a2, a3 = st.columns(3)
a1.link_button("📅 Mở Google Calendar", google_calendar_url(title, remind, details), width="stretch")
a2.download_button("⬇️ Tải file lịch nhắc .ics (hằng tháng)", build_ics(title, remind, details),
                   file_name="debtguard_nhac_tra_no.ics", mime="text/calendar", on_click="ignore", width="stretch")
a3.download_button("⬇️ Tải bản tóm tắt (.txt)", summary, file_name="debtguard_tom_tat.txt",
                   mime="text/plain", on_click="ignore", width="stretch")

st.divider()
st.caption("⚠️ **Miễn trừ trách nhiệm:** DebtGuard AI là sản phẩm mẫu phục vụ cuộc thi AIC 2026. Kết quả chỉ mang "
           "tính tham khảo, không phải quyết định tín dụng hay tư vấn tài chính. Mô hình huấn luyện trên dữ liệu công "
           "khai Give Me Some Credit (Kaggle, 2011); ngưỡng luật tài chính là giả định của nhóm. Không thu thập thông "
           "tin định danh, không lưu dữ liệu nhập.")
