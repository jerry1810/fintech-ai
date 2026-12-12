"""
DebtGuard AI – Huấn luyện, hiệu chỉnh xác suất và chọn ngưỡng (Lớp 1 – Học máy).

Dữ liệu: Give Me Some Credit (Kaggle, 2011) – file cs-training.csv (150.000 dòng).
Chạy:  python train_model.py --data duong_dan/cs-training.csv
Kết quả: model.pkl, config.json, metrics.csv, metrics_all.csv, reliability.csv
"""
import argparse
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
FEATURES = ["dti", "so_lan_tre_han", "tuoi", "so_nguoi_phu_thuoc", "ty_le_han_muc_the"]
FEATURE_LABELS = {
    "dti": "Tỷ lệ nợ/thu nhập (DTI)",
    "so_lan_tre_han": "Số lần trễ hạn 24 tháng",
    "tuoi": "Tuổi",
    "so_nguoi_phu_thuoc": "Số người phụ thuộc",
    "ty_le_han_muc_the": "Tỷ lệ hạn mức thẻ đã dùng",
}
MONOTONE = (1, 1, -1, 1, 1)  # theo thứ tự FEATURES
LATE_COLS = ["NumberOfTime30-59DaysPastDueNotWorse",
             "NumberOfTime60-89DaysPastDueNotWorse",
             "NumberOfTimes90DaysLate"]


def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    n0 = len(df)
    log = {"so_dong_goc": n0, "ty_le_vo_no_goc": round(df["SeriousDlqin2yrs"].mean(), 5)}

    # 1. Loại mã lỗi 96/98 ở các cột trễ hạn
    bad = (df[LATE_COLS] >= 96).any(axis=1)
    # 2. Loại tuổi = 0 (lỗi nhập)
    bad |= df["age"] < 18
    # 3. MonthlyIncome thiếu/0: DebtRatio khi đó là số tiền tuyệt đối, không phải tỷ lệ -> loại
    bad |= df["MonthlyIncome"].isna() | (df["MonthlyIncome"] <= 0)
    df = df.loc[~bad].copy()
    log["so_dong_sau_lam_sach"] = len(df)
    log["ty_le_vo_no_sau_lam_sach"] = round(df["SeriousDlqin2yrs"].mean(), 5)

    out = pd.DataFrame({
        "dti": df["DebtRatio"],
        "so_lan_tre_han": df[LATE_COLS].sum(axis=1),
        "tuoi": df["age"],
        "so_nguoi_phu_thuoc": df["NumberOfDependents"],
        "ty_le_han_muc_the": df["RevolvingUtilizationOfUnsecuredLines"],
    })
    y = df["SeriousDlqin2yrs"].astype(int).values
    return out, y, log


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y, p),
        "PR_AUC": average_precision_score(y, p),
        "Recall": recall_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred),
        "Brier": brier_score_loss(y, p),
        "Accuracy_thamkhao": accuracy_score(y, pred),
        "Ty_le_gan_co": pred.mean(),
        "Nguong": thr,
    }


def main(data_path, out_dir):
    X, y, log = load_and_clean(data_path)

    # Chia phân tầng 60/20/20
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    # Cắt ngoại lai ở phân vị 99 (tính trên Train) + điền trung vị
    caps = {c: float(X_tr[c].quantile(0.99)) for c in ["dti", "ty_le_han_muc_the", "so_lan_tre_han"]}
    medians = {c: float(X_tr[c].median()) for c in FEATURES}

    def prep(d):
        d = d.copy()
        for c, v in caps.items():
            d[c] = d[c].clip(upper=v)
        return d.fillna(medians)[FEATURES]

    X_tr, X_va, X_te = prep(X_tr), prep(X_va), prep(X_te)
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=50, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
            # Ràng buộc đơn điệu theo nghiệp vụ: DTI, trễ hạn, người phụ thuộc, % hạn mức thẻ
            # càng cao thì rủi ro không giảm; tuổi càng cao thì rủi ro không tăng.
            monotone_constraints=MONOTONE,
            n_jobs=-1, random_state=SEED),
    }

    rows, val_scores = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p_va = m.predict_proba(X_va)[:, 1]
        val_scores[name] = average_precision_score(y_va, p_va)
        p_te = m.predict_proba(X_te)[:, 1]
        r = evaluate(y_te, p_te, 0.5)  # ngưỡng 0,5 mặc định khi đã cân bằng lớp
        r.update({"Mo_hinh": name, "Hieu_chinh": "Không", "PR_AUC_validation": val_scores[name]})
        rows.append(r)
        print(f"{name:20s} val PR-AUC={val_scores[name]:.4f} test ROC-AUC={r['ROC_AUC']:.4f}")

    # Chọn XGBoost (có ràng buộc đơn điệu) làm mô hình chính nếu PR-AUC Validation không kém
    # mô hình tốt nhất quá 0,01: giải thích SHAP nhất quán với logic tín dụng, file mô hình nhẹ.
    top = max(val_scores, key=val_scores.get)
    best_name = "XGBoost" if val_scores["XGBoost"] >= val_scores[top] - 0.01 else top
    print("Mô hình chọn:", best_name, "| tốt nhất trên Validation:", top)
    best = models[best_name]

    # Hiệu chỉnh xác suất trên Validation (isotonic)
    calib = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic")
    calib.fit(X_va, y_va)
    p_va_c = calib.predict_proba(X_va)[:, 1]
    p_te_c = calib.predict_proba(X_te)[:, 1]

    # Chọn ngưỡng trên Validation
    # t1 (Vàng): ngưỡng cao nhất vẫn đạt Recall >= 80%
    cand = np.unique(p_va_c)[::-1]
    t1 = next(t for t in cand if recall_score(y_va, (p_va_c >= t).astype(int)) >= 0.80)
    # t2 (Đỏ): chỉ gắn cờ ~10% hồ sơ rủi ro nhất
    t2 = float(np.quantile(p_va_c, 0.90))
    t2 = max(t2, float(np.min(cand[cand > t1])) if (cand > t1).any() else t1)
    t1 = float(t1)

    for thr, tag in [(t1, "t1 (Vàng)"), (t2, "t2 (Đỏ)")]:
        r = evaluate(y_te, p_te_c, thr)
        r.update({"Mo_hinh": f"{best_name} – đã hiệu chỉnh @ {tag}", "Hieu_chinh": "Isotonic",
                  "PR_AUC_validation": average_precision_score(y_va, p_va_c)})
        rows.append(r)

    metrics_all = pd.DataFrame(rows)[["Mo_hinh", "Hieu_chinh", "Nguong", "ROC_AUC", "PR_AUC", "Recall",
                                      "Precision", "F1", "Brier", "Accuracy_thamkhao", "Ty_le_gan_co",
                                      "PR_AUC_validation"]]
    metrics_all.round(4).to_csv(f"{out_dir}/metrics_all.csv", index=False)

    # Bảng gọn chèn đề án: mô hình chọn tại t1
    main_row = metrics_all.iloc[3]
    pd.DataFrame([main_row]).round(4).to_csv(f"{out_dir}/metrics.csv", index=False)

    # Đường cong độ tin cậy
    fr, mp = calibration_curve(y_te, p_te_c, n_bins=10, strategy="quantile")
    pd.DataFrame({"xac_suat_du_doan_tb": mp, "ty_le_vo_no_thuc_te": fr}).round(4).to_csv(
        f"{out_dir}/reliability.csv", index=False)

    joblib.dump({"base": best, "calibrated": calib, "logreg": models["Logistic Regression"]},
                f"{out_dir}/model.pkl", compress=3)

    cfg = {
        "phien_ban_mo_hinh": f"DebtGuard-{best_name.replace(' ', '')}-v1",
        "ngay_huan_luyen": date.today().isoformat(),
        "mo_hinh_chon": best_name,
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "trung_vi": medians,
        "nguong_cat_ngoai_lai_p99": caps,
        "nguong_ml": {"t1_vang": t1, "t2_do": t2},
        "nguong_luat": {"dti_vang": 0.35, "dti_do": 0.50, "du_toi_thieu_ty_le": 0.10},
        "test": {"ROC_AUC": round(float(main_row["ROC_AUC"]), 4),
                 "PR_AUC": round(float(main_row["PR_AUC"]), 4),
                 "Recall_t1": round(float(main_row["Recall"]), 4),
                 "Brier": round(float(main_row["Brier"]), 4)},
        "du_lieu": {**log, "nguon": "Give Me Some Credit (Kaggle, 2011)",
                    "chia": "Train/Validation/Test = 60/20/20 phân tầng",
                    "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te))},
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    with open(f"{out_dir}/config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(metrics_all.round(4).to_string())
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cs-training.csv")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    main(a.data, a.out)
