"""DebtGuard AI – logic lõi: chỉ số tài chính, luật cảnh báo (Lớp 2), kết hợp với ML (Lớp 1),
khuyến nghị, Google Calendar và file .ics. Không phụ thuộc Streamlit để dễ kiểm thử."""
import hashlib
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from urllib.parse import urlencode

LEVELS = ["XANH", "VÀNG", "ĐỎ"]

# 3 hồ sơ mẫu (đơn vị: triệu VNĐ/tháng)
SAMPLE_PROFILES = {
    "An toàn": dict(thu_nhap=20.0, chi_tieu=10.0, tra_no_nh=2.0, tra_gop=0.0, tre_han=0),
    "Trung bình": dict(thu_nhap=12.0, chi_tieu=7.0, tra_no_nh=2.5, tra_gop=1.5, tre_han=1),
    "Hồ sơ 15 triệu": dict(thu_nhap=15.0, chi_tieu=9.0, tra_no_nh=4.0, tra_gop=2.0, tre_han=0),
}

AGE_GROUPS = {"Không rõ": None, "Dưới 25": 22, "25–34": 30, "35–44": 40, "45–54": 50, "55 trở lên": 60}


@dataclass
class Ratios:
    dti: float
    ty_le_chi_tieu: float
    du: float          # dòng tiền dư (triệu/tháng)
    ty_le_du: float    # dư / thu nhập


def compute_ratios(thu_nhap, chi_tieu, tra_no_nh, tra_gop) -> Ratios:
    if thu_nhap <= 0:
        raise ValueError("Thu nhập phải lớn hơn 0")
    no = tra_no_nh + tra_gop
    du = thu_nhap - chi_tieu - no
    return Ratios(dti=no / thu_nhap, ty_le_chi_tieu=chi_tieu / thu_nhap, du=du, ty_le_du=du / thu_nhap)


@dataclass
class RuleResult:
    level: int
    triggered: list = field(default_factory=list)


def rule_layer(r: Ratios, cfg_rules) -> RuleResult:
    """Lớp 2 – luật tài chính (ngưỡng tham khảo do nhóm đặt)."""
    dti_v, dti_d, du_min = cfg_rules["dti_vang"], cfg_rules["dti_do"], cfg_rules["du_toi_thieu_ty_le"]
    out = RuleResult(0)
    if r.du <= 1e-9:
        out.triggered.append((2, f"Dòng tiền dư = {fmt_tr(r.du)} ≤ 0: thu nhập không đủ chi tiêu và trả nợ"))
    if r.dti > dti_d:
        out.triggered.append((2, f"DTI = {r.dti:.0%} > {dti_d:.0%}"))
    if r.du > 1e-9 and r.ty_le_du < du_min:
        out.triggered.append((1, f"Dòng tiền dư = {fmt_tr(r.du)} < {du_min:.0%} thu nhập"))
    if dti_v <= r.dti <= dti_d:
        out.triggered.append((1, f"DTI = {r.dti:.0%} nằm trong vùng {dti_v:.0%}–{dti_d:.0%}"))
    out.level = max([lv for lv, _ in out.triggered], default=0)
    return out


def ml_level(p, thr):
    if p >= thr["t2_do"]:
        return 2
    if p >= thr["t1_vang"]:
        return 1
    return 0


def combine(ml_lv, rule_res: RuleResult, p):
    final = max(ml_lv, rule_res.level)
    if rule_res.level > ml_lv:
        reason = f"{LEVELS[final]} – {rule_res.triggered[0][1] if rule_res.triggered else ''} (luật tài chính ghi đè); xác suất ML: {p:.1%}"
        source = "Luật tài chính ghi đè"
    elif ml_lv > rule_res.level:
        reason = f"{LEVELS[final]} – xác suất ML {p:.1%} vượt ngưỡng của mô hình"
        source = "Mô hình ML"
    else:
        reason = f"{LEVELS[final]} – mô hình ML ({p:.1%}) và luật tài chính cùng kết luận"
        source = "ML và luật thống nhất"
    return final, source, reason


def recommend_cut(thu_nhap, du, du_min_ratio=0.10, step=0.5, buffer=0.5):
    """Mức cắt chi tiêu tối thiểu để dòng tiền dư ≥ 10% thu nhập, và mức khuyến nghị có đệm an toàn."""
    target = du_min_ratio * thu_nhap
    min_cut = max(0.0, target - du)
    if min_cut <= 0:
        return 0.0, 0.0
    rec = math.ceil((min_cut + buffer) / step - 1e-9) * step
    return round(min_cut, 2), rec


def fmt_tr(x):
    """Định dạng số triệu VNĐ kiểu Việt Nam: 1,5tr; 0đ."""
    if abs(x) < 1e-9:
        return "0đ"
    s = f"{x:,.2f}".rstrip("0").rstrip(".")
    s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s}tr"


def next_due_date(day_of_month, today=None):
    today = today or date.today()
    y, m = today.year, today.month
    d = date(y, m, day_of_month)
    if d - timedelta(days=3) < today:
        m += 1
        if m > 12:
            y, m = y + 1, 1
        d = date(y, m, day_of_month)
    return d


def google_calendar_url(title, remind_date: date, details, months=12):
    params = {
        "action": "TEMPLATE",
        "text": title,
        "dates": f"{remind_date:%Y%m%d}/{remind_date + timedelta(days=1):%Y%m%d}",
        "details": details,
        "recur": f"RRULE:FREQ=MONTHLY;COUNT={months}",
    }
    return "https://calendar.google.com/calendar/render?" + urlencode(params)


def _ics_escape(s):
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _ics_fold(line):
    """Gấp dòng dài > 75 octet theo RFC 5545 (không cắt giữa ký tự UTF-8)."""
    out, cur = [], ""
    for ch in line:
        limit = 75 if not out else 74  # dòng tiếp theo bắt đầu bằng 1 dấu cách
        if len((cur + ch).encode("utf-8")) > limit:
            out.append(cur)
            cur = ""
        cur += ch
    out.append(cur)
    return "\r\n ".join(out)


def build_ics(title, remind_date: date, details, months=12):
    # Nội dung tất định (UID theo hash, DTSTAMP theo ngày nhắc) để file không đổi giữa các lần chạy lại
    # của Streamlit → link tải luôn hợp lệ.
    now = f"{remind_date:%Y%m%d}T000000Z"
    uid = hashlib.sha1(f"{title}|{remind_date}|{details}|{months}".encode("utf-8")).hexdigest()[:24]
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//DebtGuard AI//MVP//VI", "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uid}@debtguard",
        f"DTSTAMP:{now}",
        f"DTSTART;VALUE=DATE:{remind_date:%Y%m%d}",
        f"DTEND;VALUE=DATE:{remind_date + timedelta(days=1):%Y%m%d}",
        f"RRULE:FREQ=MONTHLY;COUNT={months}",
        f"SUMMARY:{_ics_escape(title)}",
        f"DESCRIPTION:{_ics_escape(details)}",
        "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_ics_escape(title)}",
        "TRIGGER:PT8H", "END:VALARM",  # nhắc lúc 8h sáng ngày nhắc
        "END:VEVENT", "END:VCALENDAR",
    ]
    return "\r\n".join(_ics_fold(l) for l in lines) + "\r\n"
