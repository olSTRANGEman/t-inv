import json
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)

INPUT_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
ARTIFACTS_DIR = Path("models")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SIDES_TO_TRAIN = ["long", "short"]
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
N_OPTUNA_TRIALS = 20
USE_GPU = True
RANDOM_SEED = 42

HORIZON_MINS = 60
ROUNDTRIP_COST = 0.0004

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

# Исключаем служебные колонки, таргеты, фактические доходности и технические флаги наличия слоев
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


def load_data(side: str):
    df = pl.read_parquet(INPUT_FILE).sort("ts_utc")
    target_col = f"target_{side}"
    end_col = f"t_end_{side}_utc"
    ret_col = f"realized_ret_{side}"

    if ret_col not in df.columns:
        raise KeyError(f"Колонка {ret_col} не найдена. Пересобери датасет обновленным dataset_features.py.")

    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y = df[target_col].to_numpy().astype(np.int32) + 1  # 0=SL, 1=TO, 2=TP
    realized_ret = df[ret_col].to_numpy().astype(np.float64)
    sigma_gk60 = df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ts_start = df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = df[end_col].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_msk = df["ts_msk"].dt.strftime("%Y-%m-%d %H:%M").to_list()

    return X, y, realized_ret, sigma_gk60, ts_start, ts_end, ts_msk, feature_cols


def split_dev_and_holdout_test(ts_start: np.ndarray, ts_end: np.ndarray, test_fraction: float, embargo_hours: int):
    n = len(ts_start)
    test_start_idx = int(n * (1.0 - test_fraction))
    test_start_ts = ts_start[test_start_idx]
    embargo_sec = embargo_hours * 3600

    idx = np.arange(n)
    dev_mask = (idx < test_start_idx) & (ts_end < (test_start_ts - embargo_sec))
    test_mask = idx >= test_start_idx
    return np.where(dev_mask)[0], np.where(test_mask)[0]


def make_purged_walk_forward_splits(
    dev_indices: np.ndarray,
    ts_start: np.ndarray,
    ts_end: np.ndarray,
    n_splits: int,
    embargo_hours: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_dev = len(dev_indices)
    block_size = n_dev // (n_splits + 1)
    embargo_sec = embargo_hours * 3600
    splits = []

    for fold in range(1, n_splits + 1):
        val_pos_start = fold * block_size
        val_pos_end = (fold + 1) * block_size if fold < n_splits else n_dev

        val_idx = dev_indices[val_pos_start:val_pos_end]
        val_start_ts = ts_start[val_idx[0]]

        raw_train_idx = dev_indices[:val_pos_start]
        valid_train_mask = ts_end[raw_train_idx] < (val_start_ts - embargo_sec)
        train_idx = raw_train_idx[valid_train_mask]
        splits.append((train_idx, val_idx))

    return splits


def compute_directional_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """
    AUC строго на сработавших барьерах (TP vs SL), игнорируя Timeout.
    Показывает чистую способность модели предсказывать направление, а не волатильность.
    """
    touched = y_true != 1
    if touched.sum() < 10:
        return 0.5
    y_dir = (y_true[touched] == 2).astype(int)
    p_tp_cond = probs[touched, 2] / (probs[touched, 2] + probs[touched, 0] + 1e-12)
    return float(roc_auc_score(y_dir, p_tp_cond))


def compute_expected_return_bps(probs: np.ndarray, sigma: np.ndarray, side: str) -> np.ndarray:
    """
    Честное матожидание сделки в базисных пунктах (б.п.) с учетом издержек на всех исходах,
    включая Timeout (чтобы модель не могла 'прятаться' в тихом рынке).
    """
    cfg = SIDE_CONFIG[side]
    vol = np.maximum(np.nan_to_num(sigma, nan=cfg["min_sigma"]), cfg["min_sigma"]) * np.sqrt(HORIZON_MINS)
    p_sl, p_to, p_tp = probs[:, 0], probs[:, 1], probs[:, 2]

    exp_ret = (
        p_tp * (cfg["tp"] * vol)
        - p_sl * (cfg["sl"] * vol + ROUNDTRIP_COST)
        - p_to * ROUNDTRIP_COST
    )
    return exp_ret * 10000.0  # в базисных пунктах


def simulate_non_overlapping(
    ts_start: np.ndarray,
    ts_end: np.ndarray,
    y_true: np.ndarray,
    realized_ret: np.ndarray,
    score_bps: np.ndarray,
    threshold_bps: float,
) -> dict:
    """
    Симуляция последовательной торговли: максимум 1 открытая позиция одновременно.
    После входа в ts_start[i] все сигналы игнорируются до момента закрытия ts_end[i].
    """
    trades_ret = []
    trades_y = []
    busy_until = -1

    for i in range(len(ts_start)):
        if ts_start[i] <= busy_until:
            continue
        if score_bps[i] >= threshold_bps:
            trades_ret.append(realized_ret[i])
            trades_y.append(y_true[i])
            busy_until = ts_end[i]

    n_trades = len(trades_ret)
    if n_trades == 0:
        return {"n": 0}

    arr_r = np.array(trades_ret, dtype=np.float64)
    arr_y = np.array(trades_y, dtype=np.int32)

    cum_ret = np.cumsum(arr_r)
    peak = np.maximum.accumulate(np.insert(cum_ret, 0, 0.0))[1:]
    max_dd = float(np.min(cum_ret - peak))

    gross_win = arr_r[arr_r > 0].sum()
    gross_loss = -arr_r[arr_r < 0].sum()
    pf = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "n": n_trades,
        "tp_pct": float((arr_y == 2).mean() * 100),
        "to_pct": float((arr_y == 1).mean() * 100),
        "sl_pct": float((arr_y == 0).mean() * 100),
        "avg_bps": float(arr_r.mean() * 10000),
        "total_pct": float(arr_r.sum() * 100),
        "pf": pf,
        "max_dd_pct": max_dd * 100,
    }


def evaluate_linear_baseline(X: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]):
    losses, dir_aucs = [], []
    for train_idx, val_idx in splits:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=500, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[val_idx])
        losses.append(log_loss(y[val_idx], probs, labels=[0, 1, 2]))
        dir_aucs.append(compute_directional_auc(y[val_idx], probs))

    print(
        f"  [Baseline LogReg] CV MultiLogLoss: {np.mean(losses):.4f} | "
        f"Directional AUC (TP vs SL): {np.mean(dir_aucs):.4f} +/- {np.std(dir_aucs):.4f}"
    )


def build_catboost_params(trial: optuna.Trial | None = None, fixed_params: dict | None = None) -> dict:
    base = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "iterations": 2500,
        "random_seed": RANDOM_SEED,
        "verbose": False,
        "allow_writing_files": False,
    }
    if USE_GPU:
        base["task_type"] = "GPU"
        base["devices"] = "0"
    else:
        base["task_type"] = "CPU"
        base["thread_count"] = -1

    if fixed_params is not None:
        base.update(fixed_params)
        return base

    assert trial is not None
    bootstrap_type = trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli"])
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        "depth": trial.suggest_int("depth", 3, 5),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 5.0, 60.0, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 300, 2500, log=True),
        "random_strength": trial.suggest_float("random_strength", 1.0, 6.0),
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128]),
        "bootstrap_type": bootstrap_type,
    }
    if bootstrap_type == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 2.0)
    else:
        params["subsample"] = trial.suggest_float("subsample", 0.6, 0.9)

    base.update(params)
    return base


def optimize_catboost(X: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], n_trials: int):
    def objective(trial: optuna.Trial) -> float:
        params = build_catboost_params(trial=trial)
        fold_losses, fold_dir_aucs, best_iters = [], [], []

        for step, (train_idx, val_idx) in enumerate(splits):
            model = CatBoostClassifier(**params)
            model.fit(
                Pool(X[train_idx], y[train_idx]),
                eval_set=Pool(X[val_idx], y[val_idx]),
                early_stopping_rounds=100,
                verbose=False,
            )
            probs = model.predict_proba(X[val_idx])
            fold_losses.append(log_loss(y[val_idx], probs, labels=[0, 1, 2]))
            fold_dir_aucs.append(compute_directional_auc(y[val_idx], probs))
            best_iters.append(model.get_best_iteration())

            trial.report(float(np.mean(fold_losses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("mean_dir_auc", float(np.mean(fold_dir_aucs)))
        trial.set_user_attr("median_best_iter", int(np.median(best_iters)))
        return float(np.mean(fold_losses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    print(
        f"  [Optuna Best] CV MultiLogLoss: {best.value:.4f} | "
        f"Directional AUC (TP vs SL): {best.user_attrs['mean_dir_auc']:.4f} | "
        f"Median best_iter: {best.user_attrs['median_best_iter']}"
    )
    return best.params, best.user_attrs["median_best_iter"]


def print_honest_report(
    ts_start: np.ndarray,
    ts_end: np.ndarray,
    y_true: np.ndarray,
    realized_ret: np.ndarray,
    probs: np.ndarray,
    sigma: np.ndarray,
    side: str,
    thresholds_bps: list[tuple[str, float]],
    label: str,
):
    """Выводит честные метрики: Directional AUC и последовательный бэктест без перекрытий."""
    ll = log_loss(y_true, probs, labels=[0, 1, 2])
    dir_auc = compute_directional_auc(y_true, probs)
    ev_bps = compute_expected_return_bps(probs, sigma, side)

    print(f"\n=== {label} ===")
    print(f"  MultiLogLoss: {ll:.4f} | Directional AUC (TP vs SL): {dir_auc:.4f}")
    print(f"  База (все бары) -> Avg Net Ret: {realized_ret.mean() * 10000:+.2f} б.п.")
    print("  Последовательный бэктест (1 позиция за раз, без перекрытий, пороги из OOF):")

    for name, thr in thresholds_bps:
        res = simulate_non_overlapping(ts_start, ts_end, y_true, realized_ret, ev_bps, thr)
        if res["n"] == 0:
            print(f"    {name:<16s} (EV >= {thr:+6.2f} б.п.) -> сделок: 0")
            continue
        print(
            f"    {name:<16s} (EV >= {thr:+6.2f} б.п.) -> "
            f"Сделок: {res['n']:4d} | TP/TO/SL: {res['tp_pct']:4.1f}/{res['to_pct']:4.1f}/{res['sl_pct']:4.1f}% | "
            f"Avg: {res['avg_bps']:+5.2f} б.п. | Total: {res['total_pct']:+6.2f}% | "
            f"PF: {res['pf']:4.2f} | MaxDD: {res['max_dd_pct']:+6.2f}%"
        )


def run_pipeline_for_side(side: str):
    print(f"\n{'=' * 80}\nЧЕСТНЫЙ 3-КЛАССОВЫЙ ПАЙПЛАЙН: {side.upper()}\n{'=' * 80}")

    X, y, realized_ret, sigma, ts_start, ts_end, ts_msk, feature_cols = load_data(side)
    dev_idx, test_idx = split_dev_and_holdout_test(ts_start, ts_end, TEST_FRACTION, EMBARGO_HOURS)
    cv_splits = make_purged_walk_forward_splits(dev_idx, ts_start, ts_end, N_CV_SPLITS, EMBARGO_HOURS)

    print(f"Dev:  {len(dev_idx):,} строк ({ts_msk[dev_idx[0]]} -> {ts_msk[dev_idx[-1]]})")
    print(f"Test: {len(test_idx):,} строк ({ts_msk[test_idx[0]]} -> {ts_msk[test_idx[-1]]})")
    print(f"Признаков: {len(feature_cols)} | Фолдов CV: {len(cv_splits)}")

    evaluate_linear_baseline(X, y, cv_splits)
    best_params, median_iter = optimize_catboost(X, y, cv_splits, n_trials=N_OPTUNA_TRIALS)

    # Собираем Out-of-Fold прогнозы на Dev
    oof_idx_list, oof_probs_list = [], []
    for train_idx, val_idx in cv_splits:
        model_cv = CatBoostClassifier(**build_catboost_params(fixed_params=best_params))
        model_cv.fit(
            Pool(X[train_idx], y[train_idx]),
            eval_set=Pool(X[val_idx], y[val_idx]),
            early_stopping_rounds=100,
            verbose=False,
        )
        oof_idx_list.append(val_idx)
        oof_probs_list.append(model_cv.predict_proba(X[val_idx]))

    oof_idx = np.concatenate(oof_idx_list)
    oof_probs = np.vstack(oof_probs_list)
    oof_ev_bps = compute_expected_return_bps(oof_probs, sigma[oof_idx], side)

    # Фиксируем пороги строго на OOF (включая естественный порог EV >= 0 б.п. и верхние квантили)
    thresholds = [
        ("EV >= 0.0 б.п.", 0.0),
        ("EV >= +1.0 б.п.", 1.0),
        ("OOF Top 10%", float(np.quantile(oof_ev_bps, 0.90))),
        ("OOF Top 5%", float(np.quantile(oof_ev_bps, 0.95))),
        ("OOF Top 2%", float(np.quantile(oof_ev_bps, 0.98))),
    ]

    print_honest_report(
        ts_start[oof_idx], ts_end[oof_idx], y[oof_idx], realized_ret[oof_idx],
        oof_probs, sigma[oof_idx], side, thresholds,
        label=f"PURGED WALK-FORWARD OOF ({side.upper()})",
    )

    # Финальная модель на всем Dev -> слепая проверка на Holdout Test с теми же порогами из OOF
    final_iters = max(100, int(median_iter * 1.1))
    print(best_params)
    final_model = CatBoostClassifier(**build_catboost_params(fixed_params={**best_params, "iterations": final_iters}))
    final_model.fit(Pool(X[dev_idx], y[dev_idx]), verbose=False)

    test_probs = final_model.predict_proba(X[test_idx])
    print_honest_report(
        ts_start[test_idx], ts_end[test_idx], y[test_idx], realized_ret[test_idx],
        test_probs, sigma[test_idx], side, thresholds,
        label=f"HOLDOUT TEST SET ({side.upper()})",
    )

    # Топ-10 признаков
    importances = final_model.get_feature_importance()
    top_idx = np.argsort(importances)[::-1][:10]
    print(f"\n  Топ-10 признаков ({side.upper()}):")
    for rank, f_i in enumerate(top_idx, 1):
        print(f"    {rank:2d}. {feature_cols[f_i]:<35s} {importances[f_i]:.2f}")

    # Сохранение артефактов
    model_path = ARTIFACTS_DIR / f"catboost_3cls_{side}.cbm"
    preds_path = ARTIFACTS_DIR / f"holdout_preds_3cls_{side}.parquet"
    final_model.save_model(str(model_path))

    pl.DataFrame({
        "ts_utc_sec": ts_start[test_idx],
        "ts_end_sec": ts_end[test_idx],
        "y_true": y[test_idx] - 1,
        "realized_ret": realized_ret[test_idx],
        "p_sl": test_probs[:, 0],
        "p_to": test_probs[:, 1],
        "p_tp": test_probs[:, 2],
        "ev_bps": compute_expected_return_bps(test_probs, sigma[test_idx], side),
    }).write_parquet(preds_path, compression="zstd")


if __name__ == "__main__":
    for direction in SIDES_TO_TRAIN:
        run_pipeline_for_side(direction)