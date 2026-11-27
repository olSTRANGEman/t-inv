from pathlib import Path
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

INPUT_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")

SIDES_TO_INSPECT = ["long", "short"]
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
USE_GPU = True
RANDOM_SEED = 42

HORIZON_MINS = 60
ROUNDTRIP_COST = 0.0004
TOP_K_FEATURES = 8

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214, "ev_threshold_bps": 0.0},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283, "ev_threshold_bps": 0.0},
}

# Подставь сюда параметры из лучшего trial Optuna для каждой стороны
BEST_PARAMS_BY_SIDE = {
    "long": {
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 15.0,
        "min_data_in_leaf": 600,
        "random_strength": 2.0,
        "border_count": 64,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.8,
        "iterations": 1200,
    },
    "short": {
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 15.0,
        "min_data_in_leaf": 600,
        "random_strength": 2.0,
        "border_count": 64,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.8,
        "iterations": 1200,
    },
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


def load_side_data(side: str):
    df = pl.read_parquet(INPUT_FILE).sort("ts_utc")
    feature_cols = [c for c in df.columns if c not in META_COLS]

    X = df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y = df[f"target_{side}"].to_numpy().astype(np.int32) + 1  # 0=SL, 1=TO, 2=TP
    realized_ret = df[f"realized_ret_{side}"].to_numpy().astype(np.float64)
    sigma = df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ts_start = df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_msk = df["ts_msk"].dt.strftime("%Y-%m-%d %H:%M").to_list()

    return X, y, realized_ret, sigma, ts_start, ts_end, ts_msk, feature_cols


def build_dev_and_folds(ts_start: np.ndarray, ts_end: np.ndarray):
    n = len(ts_start)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600

    idx = np.arange(n)
    dev_idx = np.where((idx < test_start_idx) & (ts_end < (ts_start[test_start_idx] - embargo_sec)))[0]

    block_size = len(dev_idx) // (N_CV_SPLITS + 1)
    folds = []
    for fold in range(1, N_CV_SPLITS + 1):
        val_start = fold * block_size
        val_end = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
        val_idx = dev_idx[val_start:val_end]

        raw_train = dev_idx[:val_start]
        train_idx = raw_train[ts_end[raw_train] < (ts_start[val_idx[0]] - embargo_sec)]
        folds.append((fold, train_idx, val_idx))

    return folds


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def ev_bps(probs: np.ndarray, sigma: np.ndarray, side: str) -> np.ndarray:
    cfg = SIDE_CONFIG[side]
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * np.sqrt(HORIZON_MINS)
    exp_ret = (
        probs[:, 2] * (cfg["tp"] * vol)
        - probs[:, 0] * (cfg["sl"] * vol + ROUNDTRIP_COST)
        - probs[:, 1] * ROUNDTRIP_COST
    )
    return exp_ret * 10000.0


def backtest_fold(
    ts_start: np.ndarray,
    ts_end: np.ndarray,
    realized_ret: np.ndarray,
    scores_bps: np.ndarray,
    threshold_bps: float,
) -> tuple[int, float, float]:
    trades = []
    busy_until = -1

    for i in range(len(ts_start)):
        if ts_start[i] <= busy_until:
            continue
        if scores_bps[i] >= threshold_bps:
            trades.append(realized_ret[i])
            busy_until = ts_end[i]

    if not trades:
        return 0, 0.0, 0.0

    arr = np.array(trades, dtype=np.float64)
    avg_bps = float(arr.mean() * 10000.0)
    gross_win = arr[arr > 0].sum()
    gross_loss = -arr[arr < 0].sum()
    pf = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
    return len(arr), avg_bps, pf


def inspect_side(side: str):
    from sklearn.metrics import log_loss

    X, y, realized_ret, sigma, ts_start, ts_end, ts_msk, feature_cols = load_side_data(side)
    folds = build_dev_and_folds(ts_start, ts_end)
    cfg = SIDE_CONFIG[side]

    base_cb_params = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "random_seed": RANDOM_SEED,
        "verbose": False,
        "allow_writing_files": False,
        "task_type": "GPU" if USE_GPU else "CPU",
    }
    if USE_GPU:
        base_cb_params["devices"] = "0"
    else:
        base_cb_params["thread_count"] = -1

    base_cb_params.update(BEST_PARAMS_BY_SIDE[side])

    print(f"\n{'=' * 84}")
    print(f"ПОФОЛДОВАЯ ДИАГНОСТИКА CATBOOST: {side.upper()} (EV >= {cfg['ev_threshold_bps']:+.2f} б.п.)")
    print(f"{'=' * 84}")

    all_importances = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_num, train_idx, val_idx in folds:
        model = CatBoostClassifier(**base_cb_params)
        model.fit(
            Pool(X[train_idx], y[train_idx]),
            eval_set=Pool(X[val_idx], y[val_idx]),
            early_stopping_rounds=100,
            verbose=False,
        )

        probs = model.predict_proba(X[val_idx])
        ll = log_loss(y[val_idx], probs, labels=[0, 1, 2])
        d_auc = directional_auc(y[val_idx], probs)
        scores = ev_bps(probs, sigma[val_idx], side)
        n_tr, avg_b, pf = backtest_fold(
            ts_start[val_idx], ts_end[val_idx], realized_ret[val_idx], scores, cfg["ev_threshold_bps"]
        )

        imp = model.get_feature_importance()
        all_importances += imp / len(folds)
        top_idx = np.argsort(imp)[::-1][:TOP_K_FEATURES]
        top_str = ", ".join(f"{feature_cols[i]} ({imp[i]:.1f})" for i in top_idx)

        print(
            f"\nFold {fold_num} | Train: {len(train_idx):6d} | Val: {len(val_idx):5d} "
            f"[{ts_msk[val_idx[0]]} -> {ts_msk[val_idx[-1]]}]"
        )
        print(
            f"  BestIter: {model.get_best_iteration():4d} | LogLoss: {ll:.4f} | "
            f"DirAUC: {d_auc:.4f} | Сделок: {n_tr:3d} | Avg: {avg_b:+6.2f} б.п. | PF: {pf:4.2f}"
        )
        print(f"  Топ-{TOP_K_FEATURES} признаков: {top_str}")

    mean_top_idx = np.argsort(all_importances)[::-1][:10]
    print(f"\nСредний топ-10 признаков по всем фолдам ({side.upper()}):")
    for rank, idx_f in enumerate(mean_top_idx, 1):
        print(f"  {rank:2d}. {feature_cols[idx_f]:<35s} {all_importances[idx_f]:.2f}")


if __name__ == "__main__":
    for s in SIDES_TO_INSPECT:
        inspect_side(s)