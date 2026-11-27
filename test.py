from pathlib import Path
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

INPUT_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
RANDOM_SEED = 42

META_COLS = {
    "ts_utc", "ts_msk", "trade_date",
    "target_long", "target_short",
    "t_end_long_utc", "t_end_short_utc",
    "realized_ret_long", "realized_ret_short",
    "has_spot",
}


def get_splits(ts_start: np.ndarray, ts_end: np.ndarray):
    n = len(ts_start)
    test_start_idx = int(n * (1.0 - TEST_FRACTION))
    embargo_sec = EMBARGO_HOURS * 3600

    idx = np.arange(n)
    dev_idx = np.where((idx < test_start_idx) & (ts_end < (ts_start[test_start_idx] - embargo_sec)))[0]

    block_size = len(dev_idx) // (N_CV_SPLITS + 1)
    splits = []
    for fold in range(1, N_CV_SPLITS + 1):
        val_start = fold * block_size
        val_end = (fold + 1) * block_size if fold < N_CV_SPLITS else len(dev_idx)
        val_idx = dev_idx[val_start:val_end]
        raw_train = dev_idx[:val_start]
        train_idx = raw_train[ts_end[raw_train] < (ts_start[val_idx[0]] - embargo_sec)]
        splits.append((train_idx, val_idx))
    return splits


def directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    touched = y_true != 1
    y_dir = (y_true[touched] == 2).astype(int)
    p_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_cond))


def eval_subset(df: pl.DataFrame, cols: list[str], y: np.ndarray, splits: list):
    X = df.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    losses, dir_aucs, tp_aucs = [], [], []
    coefs = []

    for train_idx, val_idx in splits:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=500, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[val_idx])

        losses.append(log_loss(y[val_idx], probs, labels=[0, 1, 2]))
        dir_aucs.append(directional_auc(y[val_idx], probs))
        tp_aucs.append(roc_auc_score((y[val_idx] == 2).astype(int), probs[:, 2]))
        # Разница весов класса TP (2) и SL (0)
        coefs.append(pipe.named_steps["clf"].coef_[2] - pipe.named_steps["clf"].coef_[0])

    mean_coef = np.mean(coefs, axis=0)
    return float(np.mean(losses)), float(np.mean(dir_aucs)), float(np.mean(tp_aucs)), mean_coef


def run_ablation():
    df = pl.read_parquet(INPUT_FILE).sort("ts_utc")
    all_features = [c for c in df.columns if c not in META_COLS]

    vol_cols = [c for c in all_features if "vol_" in c]
    time_cols = [c for c in all_features if c in {"mins_of_day_msk", "mins_to_evening_clearing", "weekday"} or c.startswith(("time_", "weekday_"))]
    pure_dir_cols = [c for c in all_features if c not in set(vol_cols) and c not in set(time_cols)]

    groups = {
        "1. Только волатильность (артефакт барьеров)": vol_cols,
        "2. Волатильность + время суток/недели": vol_cols + time_cols,
        "3. Только направленные (без vol и времени)": pure_dir_cols,
        "4. Все признаки вместе": all_features,
    }

    ts_start = df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    for side in ["long", "short"]:
        y = df[f"target_{side}"].to_numpy().astype(np.int32) + 1
        ts_end = df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
        splits = get_splits(ts_start, ts_end)

        print(f"\n{'=' * 78}\nПРОВЕРКА ПРИРОДЫ СИГНАЛА (ABLATION): {side.upper()}\n{'=' * 78}")
        for name, cols in groups.items():
            ll, d_auc, tp_auc, mean_coef = eval_subset(df, cols, y, splits)
            print(f"  {name:<44s} ({len(cols):2d} фич) -> LogLoss: {ll:.4f} | DirAUC: {d_auc:.4f} | AUC(TP): {tp_auc:.4f}")

            if name.startswith("3."):
                top_idx = np.argsort(np.abs(mean_coef))[::-1][:8]
                top_str = ", ".join(f"{cols[i]} ({mean_coef[i]:+.3f})" for i in top_idx)
                print(f"     Топ направленных весов (TP - SL): {top_str}")


if __name__ == "__main__":
    run_ablation()