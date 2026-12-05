import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "fab_drift_int8.onnx"
DEFAULT_CALIBRATION = ROOT / "models" / "calibration.json"


def softmax(values):
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def scale_and_patch(X_raw, median, iqr, patch_size=16, min_patches=4):
    median = np.asarray(median, dtype=np.float32)
    iqr = np.asarray(iqr, dtype=np.float32)
    mask = (~np.isnan(X_raw)).astype(np.float32)
    filled = np.where(np.isnan(X_raw), median, X_raw)
    scaled = np.clip((filled - median) / iqr, -6.0, 6.0).astype(np.float32)

    n, s = scaled.shape
    target_s = max(
        patch_size * min_patches,
        int(math.ceil(s / patch_size) * patch_size),
    )
    if target_s > s:
        pad = target_s - s
        scaled = np.pad(scaled, ((0, 0), (0, pad)), constant_values=0.0)
        mask = np.pad(mask, ((0, 0), (0, pad)), constant_values=0.0)

    num_patches = target_s // patch_size
    s_patch = scaled.reshape(n, num_patches, patch_size)
    m_patch = mask.reshape(n, num_patches, patch_size)
    return np.concatenate([s_patch, m_patch], axis=-1)


def engineer_ai4i(df):
    air_t = df["Air temperature [K]"].to_numpy(dtype=np.float32)
    proc_t = df["Process temperature [K]"].to_numpy(dtype=np.float32)
    rpm = df["Rotational speed [rpm]"].to_numpy(dtype=np.float32)
    torque = df["Torque [Nm]"].to_numpy(dtype=np.float32)
    wear = df["Tool wear [min]"].to_numpy(dtype=np.float32)
    temp_diff = proc_t - air_t
    omega = rpm * (2.0 * math.pi / 60.0)
    mech_power = torque * omega
    wear_strain = wear * torque
    temp_ratio = proc_t / (air_t + 1e-5)
    torque_per_rpm = torque / (rpm + 1e-5)
    type_l = (df["Type"] == "L").to_numpy(dtype=np.float32)
    type_m = (df["Type"] == "M").to_numpy(dtype=np.float32)
    type_h = (df["Type"] == "H").to_numpy(dtype=np.float32)
    return np.stack(
        [
            air_t,
            proc_t,
            rpm,
            torque,
            wear,
            temp_diff,
            omega,
            mech_power,
            wear_strain,
            temp_ratio,
            torque_per_rpm,
            type_l,
            type_m,
            type_h,
        ],
        axis=1,
    ).astype(np.float32)


def prepare_ai4i(df, ds):
    raw = engineer_ai4i(df)
    return scale_and_patch(raw, ds["median"], ds["iqr"])


def prepare_secom(df, ds):
    drop_cols = [name for name in ["Time", "Pass/Fail"] if name in df.columns]
    sensors = df.drop(columns=drop_cols)
    if sensors.shape[1] != ds["sensor_count"]:
        raise ValueError(
            f"SECOM needs {ds['sensor_count']} sensor columns, found {sensors.shape[1]}"
        )
    active = np.asarray(ds["active_indices"], dtype=int)
    raw = sensors.iloc[:, active].to_numpy(dtype=np.float32)
    return scale_and_patch(raw, ds["median"], ds["iqr"])


def load_tokens(args, calib):
    if args.input:
        tokens = np.load(args.input)
        if tokens.ndim == 2:
            tokens = tokens[None, ...]
        if tokens.ndim != 3 or tokens.shape[-1] != 32:
            raise ValueError("Input must have shape [patches, 32] or [batch, patches, 32]")
        print("Input: prepared tokens")
        return tokens[:1].astype(np.float32), None

    if args.csv:
        import pandas as pd

        df = pd.read_csv(args.csv)
        if args.row < 0 or args.row >= len(df):
            raise ValueError(f"Row {args.row} is outside the CSV range 0 to {len(df) - 1}")
        row = df.iloc[[args.row]]
        true_label = None
        if args.dataset == "ai4i" and "Machine failure" in row.columns:
            true_label = "Fail" if int(row["Machine failure"].iloc[0]) == 1 else "Pass"
        if args.dataset == "secom" and "Pass/Fail" in row.columns:
            true_label = "Fail" if int(row["Pass/Fail"].iloc[0]) == 1 else "Pass"
        tokens = prepare_ai4i(row, calib["ai4i"]) if args.dataset == "ai4i" else prepare_secom(row, calib["secom"])
        print(f"Input: CSV row {args.row}")
        return tokens.astype(np.float32), true_label

    patches = 4 if args.dataset == "ai4i" else 30
    tokens = np.random.randn(1, patches, 32).astype(np.float32)
    print("Input: random demo tokens. The prediction is not meaningful.")
    return tokens, None


def main():
    parser = argparse.ArgumentParser(description="Run local CPU inference for the fab drift model.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to the INT8 ONNX model.")
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION), help="Path to calibration.json.")
    parser.add_argument("--dataset", choices=["ai4i", "secom"], default="ai4i", help="Dataset family for preprocessing and centroids.")
    parser.add_argument("--input", help="Path to a .npy file with prepared sensor tokens.")
    parser.add_argument("--csv", help="Path to a raw CSV file.")
    parser.add_argument("--row", type=int, default=0, help="CSV row to score. Default is 0.")
    args = parser.parse_args()

    model_path = Path(args.model)
    calibration_path = Path(args.calibration)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    calib = None
    if calibration_path.exists():
        with open(calibration_path, "r", encoding="utf-8") as f:
            calib = json.load(f)

    if args.csv and calib is None:
        raise FileNotFoundError("calibration.json is needed to preprocess a raw CSV")

    tokens, true_label = load_tokens(args, calib)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    logits, latent, recon_err = session.run(None, {"sensor_tokens": tokens})
    probs = softmax(logits)
    pred_idx = int(np.argmax(probs[0]))
    pred_label = "Fail" if pred_idx == 1 else "Pass"
    confidence = float(probs[0, pred_idx])
    recon = float(recon_err[0])

    print(f"Model: {model_path}")
    print(f"Dataset: {args.dataset}")
    print(f"Input shape: {tokens.shape}")
    if true_label is not None:
        print(f"True label: {true_label}")
    print(f"Prediction: {pred_label}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Reconstruction error: {recon:.6f}")

    if calib is not None:
        ds = calib[args.dataset]
        centroids = np.asarray(ds["centroids"], dtype=np.float32)
        latent_vec = latent[0]
        latent_norm = latent_vec / (np.linalg.norm(latent_vec) + 1e-8)
        dist = np.linalg.norm(latent_norm[None, :] - centroids, axis=-1).min()
        score = float(dist + 1.5 * recon)
        threshold = float(ds["threshold"])
        alert = score > threshold
        print(f"Anomaly score: {score:.3f}")
        print(f"Threshold: {threshold:.3f}")
        print("Alert: ANOMALY ALERT" if alert else "Alert: Normal")


if __name__ == "__main__":
    main()
