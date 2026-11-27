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

# Настройки эксперимента
SIDES_TO_TRAIN = ["long", "short"]
TEST_FRACTION = 0.20       # Последние 20% истории — неприкосновенный Holdout Test
N_CV_SPLITS = 5            # Количество фолдов Purged Walk-Forward CV внутри Dev
EMBARGO_HOURS = 24         # Буфер (эмбарго) между train и val/test в часах
N_OPTUNA_TRIALS = 10       # Число итераций подбора гиперпараметров
USE_GPU = True             # False — если нужно переключиться на CPU
RANDOM_SEED = 42

# Множители барьеров для расчета EV-скора (должны совпадать с dataset_features.py)
BARRIER_MULTS = {
    "long": {"tp": 1.25, "sl": 1.0},
    "short": {"tp": 1.25, "sl": 1.0},
}

META_COLS = {
    "ts_utc",
    "ts_msk",
    "trade_date",
    "target_long",
    "target_short",
    "t_end_long_utc",
    "t_end_short_utc",
}


def load_data(side: str):
    """
    Загружает датасет и переводит таргет {-1, 0, 1} -> {0, 1, 2}:
      0 = SL (-1), 1 = Timeout (0), 2 = TP (1).
    """
    df = pl.read_parquet(INPUT_FILE).sort("ts_utc")
    target_col = f"target_{side}"
    end_col = f"t_end_{side}_utc"

    feature_cols = [c for c in df.columns if c not in META_COLS]

    X = df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_raw = df[target_col].to_numpy().astype(np.int32)

    unique_vals = set(np.unique(y_raw).tolist())
    if not unique_vals.issubset({-1, 0, 1}):
        raise ValueError(f"Ожидались классы {{-1, 0, 1}}, но найдены: {unique_vals}")

    y = y_raw + 1  # -1 -> 0 (SL), 0 -> 1 (TO), 1 -> 2 (TP)

    ts_start = (
        df["ts_utc"]
        .dt.replace_time_zone(None)
        .cast(pl.Datetime("us"))
        .dt.epoch("s")
        .to_numpy()
    )
    ts_end = (
        df[end_col]
        .dt.replace_time_zone(None)
        .cast(pl.Datetime("us"))
        .dt.epoch("s")
        .to_numpy()
    )
    ts_msk = df["ts_msk"].to_numpy()

    return X, y, ts_start, ts_end, ts_msk, feature_cols


def split_dev_and_holdout_test(ts_start: np.ndarray, ts_end: np.ndarray, test_fraction: float, embargo_hours: int):
    """Хронологическое разбиение на Dev и Holdout Test с очисткой перекрытий (Purge + Embargo)."""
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
    """Расширяющиеся фолды Walk-Forward CV с удалением пересекающихся сделок и эмбарго."""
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


def evaluate_linear_baseline(X: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]):
    """Детектор утечек: мультиклассовая L2-логистическая регрессия."""
    losses, aucs_tp, aucs_sl = [], [], []
    for train_idx, val_idx in splits:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=500, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[val_idx])

        losses.append(log_loss(y[val_idx], probs, labels=[0, 1, 2]))
        aucs_tp.append(roc_auc_score((y[val_idx] == 2).astype(int), probs[:, 2]))
        aucs_sl.append(roc_auc_score((y[val_idx] == 0).astype(int), probs[:, 0]))

    print(
        f"  [Baseline LogReg] CV MultiLogLoss: {np.mean(losses):.4f} | "
        f"AUC(TP): {np.mean(aucs_tp):.4f} +/- {np.std(aucs_tp):.4f} | "
        f"AUC(SL): {np.mean(aucs_sl):.4f} +/- {np.std(aucs_sl):.4f}"
    )


def build_catboost_params(trial: optuna.Trial | None = None, fixed_params: dict | None = None) -> dict:
    """Формирует параметры CatBoost для 3-классовой классификации на GPU."""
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
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 50.0, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 150, 2000, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128]),
        "bootstrap_type": bootstrap_type,
    }
    if bootstrap_type == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 2.0)
    else:
        params["subsample"] = trial.suggest_float("subsample", 0.6, 0.95)

    base.update(params)
    return base


def optimize_catboost(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int,
):
    """Подбирает гиперпараметры CatBoost в Optuna по Purged Walk-Forward CV."""

    def objective(trial: optuna.Trial) -> float:
        params = build_catboost_params(trial=trial)
        fold_losses, fold_aucs_tp, fold_aucs_sl, best_iters = [], [], [], []

        for step, (train_idx, val_idx) in enumerate(splits):
            train_pool = Pool(X[train_idx], y[train_idx])
            val_pool = Pool(X[val_idx], y[val_idx])

            model = CatBoostClassifier(**params)
            model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=100, verbose=False)

            probs = model.predict_proba(val_pool)
            loss = log_loss(y[val_idx], probs, labels=[0, 1, 2])
            auc_tp = roc_auc_score((y[val_idx] == 2).astype(int), probs[:, 2])
            auc_sl = roc_auc_score((y[val_idx] == 0).astype(int), probs[:, 0])

            fold_losses.append(loss)
            fold_aucs_tp.append(auc_tp)
            fold_aucs_sl.append(auc_sl)
            best_iters.append(model.get_best_iteration())

            trial.report(float(np.mean(fold_losses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("mean_auc_tp", float(np.mean(fold_aucs_tp)))
        trial.set_user_attr("mean_auc_sl", float(np.mean(fold_aucs_sl)))
        trial.set_user_attr("median_best_iter", int(np.median(best_iters)))
        return float(np.mean(fold_losses))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2)

    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_trial = study.best_trial
    print(
        f"  [Optuna Best] CV MultiLogLoss: {best_trial.value:.4f} | "
        f"AUC(TP): {best_trial.user_attrs['mean_auc_tp']:.4f} | "
        f"AUC(SL): {best_trial.user_attrs['mean_auc_sl']:.4f} | "
        f"Median best_iter: {best_trial.user_attrs['median_best_iter']}"
    )
    return best_trial.params, best_trial.user_attrs["median_best_iter"]


def print_multiclass_tail_diagnostics(
    y_true: np.ndarray,
    probs: np.ndarray,
    tp_mult: float,
    sl_mult: float,
    label: str,
):
    """
    Оценивает качество 3-классовых предсказаний на верхнем хвосте по EV-скору:
      ev_score = tp_mult * P(TP) - sl_mult * P(SL)
    """
    p_sl = probs[:, 0]
    p_to = probs[:, 1]
    p_tp = probs[:, 2]
    ev_score = tp_mult * p_tp - sl_mult * p_sl

    ll = log_loss(y_true, probs, labels=[0, 1, 2])
    auc_tp = roc_auc_score((y_true == 2).astype(int), p_tp)
    auc_sl = roc_auc_score((y_true == 0).astype(int), p_sl)

    base_tp = (y_true == 2).mean() * 100
    base_to = (y_true == 1).mean() * 100
    base_sl = (y_true == 0).mean() * 100
    base_net_r = tp_mult * (base_tp / 100) - sl_mult * (base_sl / 100)

    print(f"\n=== {label} ===")
    print(f"  MultiLogLoss: {ll:.4f} | AUC(TP): {auc_tp:.4f} | AUC(SL): {auc_sl:.4f}")
    print(f"  База -> TP: {base_tp:5.2f}% | TO: {base_to:5.2f}% | SL: {base_sl:5.2f}% | Net R: {base_net_r:+.4f}")
    print("  Верхний хвост по EV-скору (tp_mult * P(TP) - sl_mult * P(SL)):")

    for top_pct in [20, 15, 10, 5, 2]:
        thresh = np.quantile(ev_score, 1.0 - top_pct / 100.0)
        mask = ev_score >= thresh
        n_sig = int(mask.sum())
        if n_sig == 0:
            continue

        tp_r = (y_true[mask] == 2).mean()
        to_r = (y_true[mask] == 1).mean()
        sl_r = (y_true[mask] == 0).mean()
        net_r = tp_mult * tp_r - sl_mult * sl_r

        print(
            f"    Top {top_pct:2d}% (EV >= {thresh:+.4f}) -> "
            f"TP: {tp_r * 100:5.2f}% | TO: {to_r * 100:5.2f}% | SL: {sl_r * 100:5.2f}% | "
            f"Net R: {net_r:+.4f} (сигналов: {n_sig:,})"
        )


def run_pipeline_for_side(side: str):
    print(f"\n{'=' * 75}\nЗАПУСК 3-КЛАССОВОГО ПАЙПЛАЙНА: {side.upper()}\n{'=' * 75}")

    X, y, ts_start, ts_end, ts_msk, feature_cols = load_data(side)
    dev_idx, test_idx = split_dev_and_holdout_test(ts_start, ts_end, TEST_FRACTION, EMBARGO_HOURS)
    cv_splits = make_purged_walk_forward_splits(dev_idx, ts_start, ts_end, N_CV_SPLITS, EMBARGO_HOURS)

    tp_mult = BARRIER_MULTS[side]["tp"]
    sl_mult = BARRIER_MULTS[side]["sl"]

    print(
        f"Dev:  {len(dev_idx):,} строк ({ts_msk[dev_idx[0]]} -> {ts_msk[dev_idx[-1]]}) | "
        f"TP: {(y[dev_idx] == 2).mean() * 100:.1f}% / TO: {(y[dev_idx] == 1).mean() * 100:.1f}% / SL: {(y[dev_idx] == 0).mean() * 100:.1f}%"
    )
    print(
        f"Test: {len(test_idx):,} строк ({ts_msk[test_idx[0]]} -> {ts_msk[test_idx[-1]]}) | "
        f"TP: {(y[test_idx] == 2).mean() * 100:.1f}% / TO: {(y[test_idx] == 1).mean() * 100:.1f}% / SL: {(y[test_idx] == 0).mean() * 100:.1f}%"
    )
    print(f"Признаков: {len(feature_cols)} | Фолдов Purged Walk-Forward CV: {len(cv_splits)}")

    # 1. Линейный бейзлайн (детектор утечек)
    evaluate_linear_baseline(X, y, cv_splits)

    # 2. Подбор гиперпараметров CatBoost (GPU, MultiClass) в Optuna
    best_params, median_iter = optimize_catboost(X, y, cv_splits, n_trials=N_OPTUNA_TRIALS)

    # 3. Проверка Out-of-Fold предсказаний на CV
    oof_probs, oof_targets = [], []
    for train_idx, val_idx in cv_splits:
        params_cv = build_catboost_params(fixed_params=best_params)
        model_cv = CatBoostClassifier(**params_cv)
        model_cv.fit(
            Pool(X[train_idx], y[train_idx]),
            eval_set=Pool(X[val_idx], y[val_idx]),
            early_stopping_rounds=100,
            verbose=False,
        )
        oof_probs.append(model_cv.predict_proba(X[val_idx]))
        oof_targets.append(y[val_idx])

    print_multiclass_tail_diagnostics(
        np.concatenate(oof_targets),
        np.vstack(oof_probs),
        tp_mult=tp_mult,
        sl_mult=sl_mult,
        label=f"PURGED WALK-FORWARD OOF ({side.upper()})",
    )

    # 4. Финальное обучение на всем Dev и проверка на неприкосновенном Holdout Test
    final_iters = max(100, int(median_iter * 1.1))
    final_params = build_catboost_params(fixed_params={**best_params, "iterations": final_iters})
    final_model = CatBoostClassifier(**final_params)
    final_model.fit(Pool(X[dev_idx], y[dev_idx]), verbose=False)

    test_probs = final_model.predict_proba(X[test_idx])
    print_multiclass_tail_diagnostics(
        y[test_idx],
        test_probs,
        tp_mult=tp_mult,
        sl_mult=sl_mult,
        label=f"HOLDOUT TEST SET ({side.upper()})",
    )

    # 5. Топ-15 важнейших признаков
    importances = final_model.get_feature_importance()
    top_idx = np.argsort(importances)[::-1][:15]
    print(f"\n  Топ-15 признаков ({side.upper()}):")
    for rank, f_i in enumerate(top_idx, 1):
        print(f"    {rank:2d}. {feature_cols[f_i]:<35s} {importances[f_i]:.2f}")

    # 6. Сохранение артефактов (возвращаем исходные метки -1, 0, 1 в прогнозах)
    model_path = ARTIFACTS_DIR / f"catboost_3cls_{side}.cbm"
    meta_path = ARTIFACTS_DIR / f"catboost_3cls_{side}_meta.json"
    preds_path = ARTIFACTS_DIR / f"holdout_preds_3cls_{side}.parquet"

    final_model.save_model(str(model_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "side": side,
                "class_mapping": {"-1 (SL)": 0, "0 (Timeout)": 1, "1 (TP)": 2},
                "barrier_mults": BARRIER_MULTS[side],
                "best_params": best_params,
                "final_iterations": final_iters,
                "feature_cols": feature_cols,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    ev_test = tp_mult * test_probs[:, 2] - sl_mult * test_probs[:, 0]
    pl.DataFrame({
        "ts_utc_sec": ts_start[test_idx],
        "ts_end_sec": ts_end[test_idx],
        "y_true": y[test_idx] - 1,   # обратно в {-1, 0, 1}
        "p_sl": test_probs[:, 0],
        "p_to": test_probs[:, 1],
        "p_tp": test_probs[:, 2],
        "ev_score": ev_test,
    }).write_parquet(preds_path, compression="zstd")

    print(f"\n  Сохранено: {model_path}, {meta_path}, {preds_path}")


if __name__ == "__main__":
    for direction in SIDES_TO_TRAIN:
        run_pipeline_for_side(direction)