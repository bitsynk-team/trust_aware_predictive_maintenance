"""Score final_model artefacts on the dataset_final partition files."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline"))

AI_MODEL = ROOT / "final_model/Trustplus_LightGBM.joblib"
CM_MODEL = ROOT / "final_model/CMAPSS_TrustPlus_Reference_seed42.joblib"
AI_ALL = ROOT / "dataset_final/AI4I_TrustPlus_All.csv"
AI_TEST = ROOT / "dataset_final/AI4I_TrustPlus_Test.csv"
AI_TEST_META = ROOT / "dataset_final/AI4I_TrustPlus_Test_Metadata.csv"
CM_INTERNAL = ROOT / "dataset_final/CMAPSS_FD001_Internal_Test.csv"
CM_OFFICIAL = ROOT / "dataset_final/CMAPSS_FD001_Official_Test.csv"
CM_OFFICIAL_RUL = ROOT / "dataset_final/CMAPSS_FD001_Official_RUL.csv"
HISTORY_SENSORS = [f"sensor_{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]


def r(x, n=6):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), n)


def classification_metrics(y, p, threshold=0.27):
    hat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, hat).ravel()
    return {
        "N": int(len(y)),
        "Accuracy": round(float(accuracy_score(y, hat)), 4),
        "Precision": round(float(precision_score(y, hat, zero_division=0)), 4),
        "Recall": round(float(recall_score(y, hat, zero_division=0)), 4),
        "F1": round(float(f1_score(y, hat, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y, p)), 4),
        "PR_AUC_AP": round(float(average_precision_score(y, p)), 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "threshold": threshold,
    }


def regression_metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = y > 0
    mape = float(100 * np.mean(np.abs((y[mask] - p[mask]) / y[mask]))) if mask.any() else None
    mse = float(mean_squared_error(y, p))
    return {
        "N": int(len(y)),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "MAE": round(float(mean_absolute_error(y, p)), 4),
        "MSE": round(mse, 4),
        "MAPE_percent": round(mape, 4) if mape is not None else None,
        "R2": round(float(r2_score(y, p)), 4),
    }


def history_features(x):
    z = x.sort_values(["unit_number", "cycle"])
    if not z.groupby("unit_number").cycle.diff().dropna().eq(1).all():
        raise ValueError("Complete contiguous engine histories required")
    if not z.groupby("unit_number").cycle.min().eq(1).all():
        raise ValueError("Engine histories must start at cycle 1")
    extras = {}
    for s in HISTORY_SENSORS:
        g = z.groupby("unit_number")[s]
        init = g.transform(lambda v: v.expanding().mean().iloc[np.minimum(np.arange(len(v)), 9)].to_numpy())
        m10 = g.transform(lambda v: v.rolling(10, min_periods=1).mean())
        m30 = g.transform(lambda v: v.rolling(30, min_periods=1).mean())
        m60 = g.transform(lambda v: v.rolling(60, min_periods=1).mean())
        lag = g.transform(lambda v: v.rolling(10, min_periods=1).mean().shift(20))
        extras[s + "_mean10"] = m10
        extras[s + "_mean30"] = m30
        extras[s + "_mean60"] = m60
        extras[s + "_change10"] = m10 - init
        extras[s + "_change30"] = m30 - init
        extras[s + "_slope20"] = (m10 - lag).fillna(0) / 20
    return pd.DataFrame(extras, index=z.index).reindex(x.index)


def transform_all(fp, x):
    z = fp.transform(x).copy()
    z["cycle"] = x["cycle"]
    return pd.concat([z, history_features(x)], axis=1)


def score_ai(pipe, df, partition, observations):
    prob = pipe.predict_proba(df)[:, 1]
    feat = pipe.named_steps["features"].transform(df)
    rows = []
    for i in range(len(df)):
        rows.append({
            "observation": int(observations[i]),
            "partition": partition,
            "actual": int(df["Machine failure"].iloc[i]),
            "failure_probability": r(prob[i], 8),
            "STI": r(feat.STI.iloc[i], 6),
            "Sensor_Variability": r(feat.Sensor_Variability.iloc[i], 6),
            "tool_wear": r(df.tool_wear.iloc[i], 4),
            "mechanical_power": r(float(df.torque.iloc[i] * df.rotational_speed.iloc[i]), 4),
        })
    return rows, prob


def score_cm(art, df, partition, rul_true):
    ordered = df.sort_values(["unit_number", "cycle"]).copy()
    feat = transform_all(art["feature_transformer"], ordered)
    cols = list(art["predictor_columns"])
    scaled = art["scaler"].transform(feat[cols])
    pred = np.clip(art["model"].predict(np.asarray(scaled, dtype=float)), *art["rul_bounds"])
    last = ordered.groupby("unit_number").cycle.transform("max")
    scored = ordered.assign(
        RUL_pred=pred,
        STI=feat.STI.to_numpy(),
        Sensor_Stability=feat.Sensor_Stability.to_numpy(),
        RUL_true=np.asarray(rul_true, dtype=float) if not isinstance(rul_true, pd.Series) else rul_true.to_numpy(),
        endpoint=ordered.cycle.eq(last).astype(int),
        partition=partition,
    )
    if isinstance(rul_true, pd.Series):
        scored["RUL_true"] = rul_true.loc[ordered.index].to_numpy()
    rows = []
    for _, row in scored.iterrows():
        rows.append({
            "observation": len(rows) + 1,
            "partition": partition,
            "unit_number": int(row.unit_number),
            "cycle": int(row.cycle),
            "RUL_true": r(row.RUL_true, 2),
            "RUL_pred": r(row.RUL_pred, 4),
            "STI": r(row.STI, 6),
            "Sensor_Stability": r(row.Sensor_Stability, 6),
            "endpoint": int(row.endpoint),
        })
    return rows, scored, cols


def main():
    ai_all = pd.read_csv(AI_ALL)
    ai_test = pd.read_csv(AI_TEST)
    ai_meta = pd.read_csv(AI_TEST_META)
    if not ai_all.iloc[ai_meta.row_index].reset_index(drop=True).equals(ai_test):
        raise ValueError("AI4I test rows do not match AI4I_TrustPlus_All.csv metadata")

    ai_pipe = joblib.load(AI_MODEL)
    ai_all_rows, ai_all_prob = score_ai(ai_pipe, ai_all, "all", np.arange(1, len(ai_all) + 1))
    ai_test_rows, ai_test_prob = score_ai(ai_pipe, ai_test, "test", ai_meta.UDI.to_numpy())
    ai_rows = ai_all_rows + ai_test_rows

    cm_art = joblib.load(CM_MODEL)
    cm_internal = pd.read_csv(CM_INTERNAL)
    internal_rows, internal_scored, cols = score_cm(cm_art, cm_internal, "internal", cm_internal.RUL)

    official = pd.read_csv(CM_OFFICIAL)
    gt = pd.read_csv(CM_OFFICIAL_RUL)
    last = official.groupby("unit_number").cycle.transform("max")
    official_rul = official.unit_number.map(gt.set_index("unit_number").RUL) + last - official.cycle
    official_rows, official_scored, _ = score_cm(cm_art, official, "official", official_rul)
    cm_rows = internal_rows + official_rows

    official_end = official_scored.loc[official_scored.endpoint.eq(1)].sort_values("unit_number")
    payload = {
        "source": {
            "ai4i_all_csv": "dataset_final/AI4I_TrustPlus_All.csv",
            "ai4i_test_csv": "dataset_final/AI4I_TrustPlus_Test.csv",
            "cmapss_internal_csv": "dataset_final/CMAPSS_FD001_Internal_Test.csv",
            "cmapss_official_csv": "dataset_final/CMAPSS_FD001_Official_Test.csv",
            "ai4i_model": "final_model/Trustplus_LightGBM.joblib",
            "cmapss_model": "final_model/CMAPSS_TrustPlus_Reference_seed42.joblib",
            "ai4i_features": list(ai_pipe.named_steps["scale"].feature_names_in_),
            "cmapss_features": cols,
            "ai4i_all_rows": int(len(ai_all)),
            "ai4i_test_rows": int(len(ai_test)),
            "cmapss_internal_rows": int(len(cm_internal)),
            "cmapss_official_rows": int(len(official)),
        },
        "metrics": {
            "ai4i": [
                {"Partition": "All", **classification_metrics(ai_all["Machine failure"].to_numpy(), ai_all_prob)},
                {"Partition": "Test", **classification_metrics(ai_test["Machine failure"].to_numpy(), ai_test_prob)},
            ],
            "cmapss": [
                {"Partition": "Internal test cycles", **regression_metrics(internal_scored.RUL_true, internal_scored.RUL_pred)},
                {"Partition": "Official FD001 endpoints", **regression_metrics(official_end.RUL_true, official_end.RUL_pred)},
            ],
        },
        "ai": ai_rows,
        "cm": cm_rows,
    }
    out = ROOT / "trustaware_data.js"
    with out.open("w") as f:
        f.write("window.TRUSTAWARE_DATA=")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")
    print("wrote", out, "bytes", out.stat().st_size)
    print("ai", len(ai_rows), "cm", len(cm_rows))
    print("metrics", json.dumps(payload["metrics"], indent=2))
    print("first ai test", ai_test_rows[0])
    print("first cm internal", internal_rows[0])
    print("first official endpoint", next(row for row in official_rows if row["endpoint"] == 1))


if __name__ == "__main__":
    main()
