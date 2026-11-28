import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostClassifier

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models/final_artifacts")
META_FILE = ARTIFACTS_DIR / "artifacts_meta.json"

# Если None — берет все бары новее max_known_ts_sec из artifacts_meta.json.
# Можно указать конкретный unix timestamp (в секундах) или "all" для пересчета всего файла.
FORWARD_START_OVERRIDE = None
BATCH_SIZE = 1024

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}


class SequenceClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = self.drop(self.norm(out[:, -1, :]))
        return self.head(h)


def build_raw_sequences(raw_df: pl.DataFrame, seq_len: int):
    eps = 1e-9
    df = raw_df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    vol_f = pl.col("imoexf_volume").cast(pl.Float64)
    v_mean_30 = vol_f.rolling_mean(30).over("trade_date")

    raw_feat_exprs = [
        (pl.col("imoexf_close") / pl.col("imoexf_open") - 1.0).alias("raw_body_ret"),
        (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps) - 1.0).alias("raw_range"),
        ((pl.col("imoexf_close") - pl.col("imoexf_low")) / (pl.col("imoexf_high") - pl.col("imoexf_low") + eps)).alias("raw_clv"),
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(1).over("trade_date")).log().alias("raw_ret_1"),
        (vol_f / (v_mean_30 + eps)).alias("raw_rvol_30"),
    ]
    if "basis_rel" in df.columns:
        raw_feat_exprs.append(pl.col("basis_rel").alias("raw_basis_rel"))
    if "cnyrubf_close" in df.columns:
        raw_feat_exprs.append(
            (pl.col("cnyrubf_close") / pl.col("cnyrubf_close").shift(1).over("trade_date")).log().alias("raw_cny_ret_1")
        )
    if "usdrubf_close" in df.columns:
        raw_feat_exprs.append(
            (pl.col("usdrubf_close") / pl.col("usdrubf_close").shift(1).over("trade_date")).log().alias("raw_usd_ret_1")
        )

    df = df.with_columns(raw_feat_exprs)
    seq_cols = [c for c in df.columns if c.startswith("raw_")]

    seq_mat = df.select([pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in seq_cols]).to_numpy()
    ts_arr = df["ts_utc_sec"].to_numpy()
    dates = df["trade_date"].to_list()

    n = len(df)
    n_f = len(seq_cols)
    seqs = np.zeros((n, seq_len, n_f), dtype=np.float32)
    valid_seq = np.zeros(n, dtype=bool)

    run_len = 0
    prev_date = None
    for i in range(n):
        d = dates[i]
        if d == prev_date:
            run_len += 1
        else:
            run_len = 1
            prev_date = d

        if run_len >= seq_len:
            seqs[i] = seq_mat[i - seq_len + 1 : i + 1]
            valid_seq[i] = True

    return ts_arr, seqs, valid_seq


def predict_rnn_batched(model: nn.Module, seqs_scaled: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    n = len(seqs_scaled)
    probs_out = np.empty((n, 3), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n, BATCH_SIZE):
            xb = torch.from_numpy(seqs_scaled[start : start + BATCH_SIZE]).to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
            else:
                logits = model(xb)
            probs_out[start : start + BATCH_SIZE] = torch.softmax(logits.float(), dim=-1).cpu().numpy()

    row_sums = probs_out.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0.0, probs_out / row_sums, 1.0 / 3.0)


def probs_to_ev_bps(probs: np.ndarray, sigma: np.ndarray, side: str, horizon_mins: int, cost: float) -> np.ndarray:
    cfg = SIDE_CONFIG[side]
    sqrt_h = np.sqrt(float(horizon_mins))
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * sqrt_h
    p_sl, p_to, p_tp = probs[:, 0], probs[:, 1], probs[:, 2]
    return (p_tp * (cfg["tp"] * vol) - p_sl * (cfg["sl"] * vol + cost) - p_to * cost) * 10000.0


def main():
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_cols"]
    seq_len: int = int(meta["seq_len"])
    horizon_mins: int = int(meta["horizon_mins"])
    cost: float = float(meta["roundtrip_cost"])
    cutoff_ts: int = int(meta["max_known_ts_sec"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ml_df = (
        pl.read_parquet(ML_DATASET_FILE)
        .sort("ts_utc")
        .with_columns(
            pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec")
        )
    )

    if FORWARD_START_OVERRIDE == "all":
        fwd_ml = ml_df
    elif isinstance(FORWARD_START_OVERRIDE, int):
        fwd_ml = ml_df.filter(pl.col("ts_utc_sec") >= FORWARD_START_OVERRIDE)
    else:
        fwd_ml = ml_df.filter(pl.col("ts_utc_sec") > cutoff_ts)

    if len(fwd_ml) == 0:
        print("Новых строк после cutoff_ts не найдено. Проверь обновление ml_dataset_imoexf_1m.parquet.")
        return

    raw_df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    ts_seq, seqs_all, valid_seq_all = build_raw_sequences(raw_df, seq_len)
    seq_map = {int(ts): i for i, ts in enumerate(ts_seq) if valid_seq_all[i]}

    ts_fwd = fwd_ml["ts_utc_sec"].to_numpy()
    seq_row_idx = np.array([seq_map.get(int(t), -1) for t in ts_fwd], dtype=np.int64)
    keep = seq_row_idx >= 0

    if not keep.any():
        print("Недостаточно непрерывных внутридневных свечей (нужно минимум 30 баров подряд) для новых данных.")
        return

    fwd_ml = fwd_ml.filter(pl.Series(keep))
    ts_fwd = ts_fwd[keep]
    seqs_fwd = seqs_all[seq_row_idx[keep]]

    X_tab = fwd_ml.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    sigma_fwd = fwd_ml["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    print(f"Форвард-инференс на {len(fwd_ml)} барах (device={device})...")

    for side in ["long", "short"]:
        cb_model = CatBoostClassifier()
        cb_model.load_model(str(ARTIFACTS_DIR / f"catboost_{side}.cbm"))
        cb_probs = cb_model.predict_proba(X_tab)

        scaler = joblib.load(ARTIFACTS_DIR / f"scaler_{side}.joblib")
        n_rows, t_len, n_f = seqs_fwd.shape
        seqs_scaled = np.clip(scaler.transform(seqs_fwd.reshape(-1, n_f)), -10.0, 10.0)
        seqs_scaled = seqs_scaled.reshape(n_rows, t_len, n_f).astype(np.float32)

        ckpt = torch.load(ARTIFACTS_DIR / f"ckpt_{side}_final.pt", map_location=device)
        params = ckpt["params"]
        rnn_model = SequenceClassifier(
            input_size=int(ckpt["input_size"]),
            hidden_size=int(params["hidden_size"]),
            num_layers=int(ckpt["num_layers"]),
            dropout=float(params["dropout"]),
        ).to(device)
        rnn_model.load_state_dict(ckpt["model_state_dict"])
        rnn_probs = predict_rnn_batched(rnn_model, seqs_scaled, device)

        del rnn_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        out_df = pl.DataFrame({
            "ts_utc_sec": ts_fwd,
            "cb_p_sl": cb_probs[:, 0],
            "cb_p_to": cb_probs[:, 1],
            "cb_p_tp": cb_probs[:, 2],
            "ev_cb_bps": probs_to_ev_bps(cb_probs, sigma_fwd, side, horizon_mins, cost),
            "rnn_p_sl": rnn_probs[:, 0],
            "rnn_p_to": rnn_probs[:, 1],
            "rnn_p_tp": rnn_probs[:, 2],
            "ev_rnn_bps": probs_to_ev_bps(rnn_probs, sigma_fwd, side, horizon_mins, cost),
        }).sort("ts_utc_sec")

        out_path = ARTIFACTS_DIR / f"forward_{side}.parquet"
        out_df.write_parquet(out_path)
        print(f"  [{side.upper()}] Сохранено {len(out_df)} прогнозов -> {out_path}")


if __name__ == "__main__":
    main()