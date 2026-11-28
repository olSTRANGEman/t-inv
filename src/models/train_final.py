import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models/final_artifacts")
CB_PARAMS_FILE = ARTIFACTS_DIR / "best_cb_params.json"

HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
RANDOM_SEED = 42

SEQ_LEN = 30
NUM_LAYERS = 1
BATCH_SIZE = 512
EPOCHS = 8

RNN_BEST_PARAMS = {
    "long": {
        "hidden_size": 64,
        "dropout": 0.3,
        "weight_decay": 0.05,
        "lr": 0.001,
    },
    "short": {
        "hidden_size": 64,
        "dropout": 0.5,
        "weight_decay": 0.05,
        "lr": 0.001,
    },
}

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

DEFAULT_CB_PARAMS = {
    "loss_function": "MultiClass",
    "eval_metric": "MultiClass",
    "iterations": 1200,
    "learning_rate": 0.03,
    "depth": 4,
    "l2_leaf_reg": 15.0,
    "min_data_in_leaf": 600,
    "random_strength": 2.0,
    "border_count": 64,
    "bootstrap_type": "Bayesian",
    "bagging_temperature": 0.8,
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}

META_COLS = {
    "ts_utc",
    "ts_msk",
    "trade_date",
    "target_long",
    "target_short",
    "t_end_long_utc",
    "t_end_short_utc",
    "realized_ret_long",
    "realized_ret_short",
    "has_spot",
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cb_params_for_side(side: str, use_gpu: bool) -> dict:
    params = dict(DEFAULT_CB_PARAMS)
    if CB_PARAMS_FILE.exists():
        loaded = json.loads(CB_PARAMS_FILE.read_text(encoding="utf-8"))
        if side in loaded:
            params.update(loaded[side])

    params["verbose"] = False
    params["allow_writing_files"] = False
    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"
    else:
        params["task_type"] = "CPU"
        params["thread_count"] = -1
    return params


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

    return ts_arr, seqs, valid_seq, seq_cols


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


def fit_scale_seqs(train_seqs: np.ndarray, eval_seqs: np.ndarray):
    n_tr, t_len, n_f = train_seqs.shape
    scaler = RobustScaler()
    tr_scaled = np.clip(scaler.fit_transform(train_seqs.reshape(-1, n_f)), -10.0, 10.0)
    tr_scaled = tr_scaled.reshape(n_tr, t_len, n_f).astype(np.float32)

    n_ev = eval_seqs.shape[0]
    ev_scaled = np.clip(scaler.transform(eval_seqs.reshape(-1, n_f)), -10.0, 10.0)
    ev_scaled = ev_scaled.reshape(n_ev, t_len, n_f).astype(np.float32)
    return tr_scaled, ev_scaled, scaler


def predict_rnn_batched(
    model: nn.Module,
    seqs_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    n = len(seqs_scaled)
    probs_out = np.empty((n, 3), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(seqs_scaled[start : start + batch_size]).to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
            else:
                logits = model(xb)
            probs_out[start : start + batch_size] = torch.softmax(logits.float(), dim=-1).cpu().numpy()

    row_sums = probs_out.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0.0, probs_out / row_sums, 1.0 / 3.0)


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def probs_to_ev_bps(probs: np.ndarray, sigma: np.ndarray, side: str) -> np.ndarray:
    cfg = SIDE_CONFIG[side]
    sqrt_h = np.sqrt(float(HORIZON_MINS))
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * sqrt_h
    p_sl, p_to, p_tp = probs[:, 0], probs[:, 1], probs[:, 2]
    return (p_tp * (cfg["tp"] * vol) - p_sl * (cfg["sl"] * vol + ROUNDTRIP_COST) - p_to * ROUNDTRIP_COST) * 10000.0


def train_rnn_with_checkpoint(
    stage_tag: str,
    tr_seqs: np.ndarray,
    tr_y: np.ndarray,
    ev_seqs: np.ndarray,
    ev_y: np.ndarray,
    params: dict,
    ckpt_path: Path,
    device: torch.device,
) -> tuple[np.ndarray, RobustScaler]:
    tr_s, ev_s, scaler = fit_scale_seqs(tr_seqs, ev_seqs)
    n_f = tr_s.shape[-1]

    model = SequenceClassifier(
        input_size=n_f,
        hidden_size=params["hidden_size"],
        num_layers=NUM_LAYERS,
        dropout=params["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.6, patience=2
    )
    criterion = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(tr_s)
    y_tr_t = torch.from_numpy(tr_y).long()

    best_loss = float("inf")
    best_epoch = 0
    n_tr = len(tr_y)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, BATCH_SIZE):
            idx_b = perm[start : start + BATCH_SIZE]
            xb = x_tr_t[idx_b].to(device, non_blocking=True)
            yb = y_tr_t[idx_b].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

        ev_probs = predict_rnn_batched(model, ev_s, device, batch_size=max(BATCH_SIZE, 1024))
        ev_loss = float(log_loss(ev_y, ev_probs, labels=[0, 1, 2]))
        scheduler.step(ev_loss)

        if ev_loss < best_loss:
            best_loss = ev_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "val_logloss": best_loss,
                    "input_size": n_f,
                    "num_layers": NUM_LAYERS,
                    "seq_len": SEQ_LEN,
                    "model_state_dict": model.state_dict(),
                    "params": params,
                },
                ckpt_path,
            )

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_probs = predict_rnn_batched(model, ev_s, device, batch_size=max(BATCH_SIZE, 1024))
    best_auc = directional_auc(ev_y, best_probs)

    print(
        f"  [{stage_tag}] Чекпоинт epoch={best_epoch}/{EPOCHS} | "
        f"LogLoss={best_loss:.4f} | DirAUC={best_auc:.4f} | saved={ckpt_path.name}"
    )

    del model, optimizer, scheduler, x_tr_t, y_tr_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_probs, scaler


def process_side(
    side: str,
    ml_df: pl.DataFrame,
    feature_cols: list[str],
    seqs_all: np.ndarray,
    seq_map: dict[int, int],
    device: torch.device,
) -> int:
    params = RNN_BEST_PARAMS[side]
    cb_cfg = get_cb_params_for_side(side, device.type == "cuda")

    X_tab = ml_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_tab = ml_df[f"target_{side}"].to_numpy().astype(np.int32) + 1
    sigma_tab = ml_df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ts_start = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = ml_df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    seq_row_idx = np.array([seq_map.get(int(t), -1) for t in ts_start], dtype=np.int64)
    keep = seq_row_idx >= 0
    X_tab = X_tab[keep]
    y_tab = y_tab[keep]
    sigma_tab = sigma_tab[keep]
    ts_start = ts_start[keep]
    ts_end = ts_end[keep]
    seqs = seqs_all[seq_row_idx[keep]]

    n = len(y_tab)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600
    idx = np.arange(n)

    dev_idx = np.where((idx < test_start_idx) & (ts_end < (ts_start[test_start_idx] - embargo_sec)))[0]
    test_idx = np.where(idx >= test_start_idx)[0]

    block_size = len(dev_idx) // (N_CV_SPLITS + 1)
    cv_splits = []
    for fold in range(1, N_CV_SPLITS + 1):
        val_s = fold * block_size
        val_e = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
        val_i = dev_idx[val_s:val_e]
        raw_tr = dev_idx[:val_s]
        tr_i = raw_tr[ts_end[raw_tr] < (ts_start[val_i[0]] - embargo_sec)]
        cv_splits.append((tr_i, val_i))

    print(f"\n=== ОБУЧЕНИЕ ФИНАЛЬНЫХ МОДЕЛЕЙ: {side.upper()} ===")
    oof_ts, oof_cb_p, oof_rnn_p, oof_sig = [], [], [], []

    for fold_idx, (tr_i, val_i) in enumerate(cv_splits, 1):
        cb_model = CatBoostClassifier(**cb_cfg)
        cb_model.fit(
            Pool(X_tab[tr_i], y_tab[tr_i]),
            eval_set=Pool(X_tab[val_i], y_tab[val_i]),
            early_stopping_rounds=80,
            verbose=False,
        )
        cb_probs = cb_model.predict_proba(X_tab[val_i])

        ckpt_fold = ARTIFACTS_DIR / f"ckpt_{side}_fold{fold_idx}.pt"
        rnn_probs, _ = train_rnn_with_checkpoint(
            f"{side.upper()} Fold {fold_idx}/{N_CV_SPLITS}",
            seqs[tr_i], y_tab[tr_i], seqs[val_i], y_tab[val_i],
            params=params, ckpt_path=ckpt_fold, device=device,
        )

        oof_ts.append(ts_start[val_i])
        oof_cb_p.append(cb_probs)
        oof_rnn_p.append(rnn_probs)
        oof_sig.append(sigma_tab[val_i])

    oof_ts_arr = np.concatenate(oof_ts)
    oof_cb_arr = np.vstack(oof_cb_p)
    oof_rnn_arr = np.vstack(oof_rnn_p)
    oof_sig_arr = np.concatenate(oof_sig)

    oof_df = pl.DataFrame({
        "ts_utc_sec": oof_ts_arr,
        "cb_p_sl": oof_cb_arr[:, 0],
        "cb_p_to": oof_cb_arr[:, 1],
        "cb_p_tp": oof_cb_arr[:, 2],
        "ev_cb_bps": probs_to_ev_bps(oof_cb_arr, oof_sig_arr, side),
        "rnn_p_sl": oof_rnn_arr[:, 0],
        "rnn_p_to": oof_rnn_arr[:, 1],
        "rnn_p_tp": oof_rnn_arr[:, 2],
        "ev_rnn_bps": probs_to_ev_bps(oof_rnn_arr, oof_sig_arr, side),
    }).sort("ts_utc_sec")

    cb_final = CatBoostClassifier(**cb_cfg)
    cb_final.fit(Pool(X_tab[dev_idx], y_tab[dev_idx]), verbose=False)
    cb_final.save_model(str(ARTIFACTS_DIR / f"catboost_{side}.cbm"))
    test_cb_probs = cb_final.predict_proba(X_tab[test_idx])

    val_tail_start = int(len(dev_idx) * 0.85)
    rnn_tr_idx = dev_idx[:val_tail_start]
    rnn_val_idx = dev_idx[val_tail_start:]

    ckpt_final = ARTIFACTS_DIR / f"ckpt_{side}_final.pt"
    _, final_scaler = train_rnn_with_checkpoint(
        f"{side.upper()} Final Dev",
        seqs[rnn_tr_idx], y_tab[rnn_tr_idx], seqs[rnn_val_idx], y_tab[rnn_val_idx],
        params=params, ckpt_path=ckpt_final, device=device,
    )
    joblib.dump(final_scaler, ARTIFACTS_DIR / f"scaler_{side}.joblib")

    ckpt_data = torch.load(ckpt_final, map_location=device)
    n_te, t_len, n_f = seqs[test_idx].shape
    test_s = np.clip(final_scaler.transform(seqs[test_idx].reshape(-1, n_f)), -10.0, 10.0)
    test_s = test_s.reshape(n_te, t_len, n_f).astype(np.float32)

    best_model = SequenceClassifier(
        input_size=n_f,
        hidden_size=params["hidden_size"],
        num_layers=NUM_LAYERS,
        dropout=params["dropout"],
    ).to(device)
    best_model.load_state_dict(ckpt_data["model_state_dict"])
    test_rnn_probs = predict_rnn_batched(best_model, test_s, device, batch_size=max(BATCH_SIZE, 1024))
    del best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    holdout_df = pl.DataFrame({
        "ts_utc_sec": ts_start[test_idx],
        "cb_p_sl": test_cb_probs[:, 0],
        "cb_p_to": test_cb_probs[:, 1],
        "cb_p_tp": test_cb_probs[:, 2],
        "ev_cb_bps": probs_to_ev_bps(test_cb_probs, sigma_tab[test_idx], side),
        "rnn_p_sl": test_rnn_probs[:, 0],
        "rnn_p_to": test_rnn_probs[:, 1],
        "rnn_p_tp": test_rnn_probs[:, 2],
        "ev_rnn_bps": probs_to_ev_bps(test_rnn_probs, sigma_tab[test_idx], side),
    }).sort("ts_utc_sec")

    oof_df.write_parquet(ARTIFACTS_DIR / f"oof_{side}.parquet")
    holdout_df.write_parquet(ARTIFACTS_DIR / f"holdout_{side}.parquet")
    print(f"Сохранены артефакты [{side.upper()}]: oof_{side}.parquet, holdout_{side}.parquet, scaler_{side}.joblib")
    return int(ts_start[-1])


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ml_df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    raw_df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    feature_cols = [c for c in ml_df.columns if c not in META_COLS]

    ts_seq, seqs_all, valid_seq_all, seq_cols = build_raw_sequences(raw_df, SEQ_LEN)
    seq_map = {int(ts): i for i, ts in enumerate(ts_seq) if valid_seq_all[i]}

    max_ts_by_side = {}
    for side in ["long", "short"]:
        max_ts_by_side[side] = process_side(side, ml_df, feature_cols, seqs_all, seq_map, device)

    meta = {
        "feature_cols": feature_cols,
        "seq_cols": seq_cols,
        "seq_len": SEQ_LEN,
        "horizon_mins": HORIZON_MINS,
        "roundtrip_cost": ROUNDTRIP_COST,
        "max_known_ts_sec": min(max_ts_by_side.values()),
    }
    (ARTIFACTS_DIR / "artifacts_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nМетаданные сохранены в {ARTIFACTS_DIR / 'artifacts_meta.json'}")


if __name__ == "__main__":
    main()