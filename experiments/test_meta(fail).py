from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler

ML_DATASET_FILE = Path("data/processed/ml_dataset_imoexf_1m.parquet")
RAW_DATASET_FILE = Path("data/processed/dataset_imoexf_1m.parquet")
OUT_DIR = Path("models/meta_oof_experiments")

HORIZON_MINS = 30
ROUNDTRIP_COST = 0.0004
TEST_FRACTION = 0.20
N_CV_SPLITS = 5
EMBARGO_HOURS = 24
RANDOM_SEED = 42

SEQ_LEN = 30
BATCH_SIZE = 512
EPOCHS = 8

# Низкий порог Primary дает Meta-модели достаточно кандидатов для фильтрации
PRIMARY_EV_THR_BPS = 0.0
W_NN_PRIMARY = {"long": 0.30, "short": 0.20}
META_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60]

SIDE_CONFIG = {
    "long": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000214},
    "short": {"tp": 1.25, "sl": 1.0, "min_sigma": 0.000283},
}

CB_PRIMARY_PARAMS = {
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

CB_META_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "iterations": 600,
    "learning_rate": 0.025,
    "depth": 3,
    "l2_leaf_reg": 25.0,
    "min_data_in_leaf": 80,
    "random_strength": 2.5,
    "bootstrap_type": "Bayesian",
    "bagging_temperature": 1.0,
    "auto_class_weights": "Balanced",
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


# ---------------------------------------------------------------------------
# 1. Каузальные режимные модели: GARCH(1,1) и Forward-only Gaussian HMM
# ---------------------------------------------------------------------------

def fit_garch11_mle(returns: np.ndarray) -> tuple[float, float, float, float]:
    """Оценка GARCH(1,1) по train-доходностям (в %). Возвращает (omega, alpha, beta, init_var)."""
    r = np.nan_to_num(returns, nan=0.0) * 100.0
    var0 = float(np.var(r)) + 1e-8

    def neg_loglik(theta):
        omega, alpha, beta = theta
        if omega <= 1e-8 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
            return 1e12
        n = len(r)
        s2 = np.empty(n, dtype=np.float64)
        s2[0] = var0
        for t in range(1, n):
            s2[t] = omega + alpha * (r[t - 1] ** 2) + beta * s2[t - 1]
        return float(0.5 * np.sum(np.log(s2) + (r ** 2) / s2))

    # Используем подвыборку последних 25k баров train для быстрой и стабильной MLE
    r_sub = r[-25000:] if len(r) > 25000 else r
    r = r_sub
    var0 = float(np.var(r)) + 1e-8

    res = minimize(
        neg_loglik,
        x0=np.array([0.05 * var0, 0.08, 0.87]),
        method="Nelder-Mead",
        options={"maxiter": 400},
    )
    if res.success and res.fun < 1e11:
        omega, alpha, beta = res.x
        if omega > 1e-8 and alpha >= 0.0 and beta >= 0.0 and (alpha + beta) < 0.999:
            return float(omega), float(alpha), float(beta), var0

    return float(0.05 * var0), 0.08, 0.87, var0


def filter_garch11_causal(returns: np.ndarray, params: tuple[float, float, float, float]) -> np.ndarray:
    """Строго каузальная рекурсия условной волатильности sigma_t (в долях)."""
    omega, alpha, beta, init_var = params
    r = np.nan_to_num(returns, nan=0.0) * 100.0
    n = len(r)
    s2 = np.empty(n, dtype=np.float64)
    s2[0] = init_var
    for t in range(1, n):
        s2[t] = omega + alpha * (r[t - 1] ** 2) + beta * s2[t - 1]
    return np.sqrt(np.maximum(s2, 1e-12)) / 100.0


def fit_hmm_and_filter_causal(
    train_obs: np.ndarray,
    full_obs: np.ndarray,
    n_states: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Обучает GaussianHMM на train_obs, сортирует состояния по волатильности (колонка 1),
    затем прогоняет СТРОГО КАУЗАЛЬНЫЙ прямой фильтр P(S_t | X_{1:t}) по full_obs.
    """
    scaler = StandardScaler()
    tr_s = np.clip(scaler.fit_transform(np.nan_to_num(train_obs, nan=0.0)), -8.0, 8.0)
    all_s = np.clip(scaler.transform(np.nan_to_num(full_obs, nan=0.0)), -8.0, 8.0)

    # Для скорости и стабильности обучаем на последних 40k строках train
    tr_fit = tr_s[-40000:] if len(tr_s) > 40000 else tr_s
    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=80,
        random_state=RANDOM_SEED,
    )
    hmm.fit(tr_fit)

    # Сортируем состояния по среднему значению волатильности (индекс 1)
    order = np.argsort(hmm.means_[:, 1])
    means = hmm.means_[order]
    raw_cov = hmm.covars_
    cov_diag = np.diagonal(raw_cov, axis1=1, axis2=2) if raw_cov.ndim == 3 else raw_cov
    cov_diag = np.maximum(cov_diag[order], 1e-6)
    transmat = np.clip(hmm.transmat_[np.ix_(order, order)], 1e-12, 1.0)
    startprob = np.clip(hmm.startprob_[order], 1e-12, 1.0)

    # Логарифм плотности многомерного диагонального Гаусса: (T, K)
    T, D = all_s.shape
    log_B = np.empty((T, n_states), dtype=np.float64)
    const_term = D * np.log(2.0 * np.pi)
    for k in range(n_states):
        diff = all_s - means[k]
        log_det = np.sum(np.log(cov_diag[k]))
        mahal = np.sum((diff ** 2) / cov_diag[k], axis=1)
        log_B[:, k] = -0.5 * (const_term + log_det + mahal)

    log_A = np.log(transmat)
    probs = np.empty((T, n_states), dtype=np.float64)

    log_alpha = np.log(startprob) + log_B[0]
    log_alpha -= logsumexp(log_alpha)
    probs[0] = np.exp(log_alpha)

    for t in range(1, T):
        log_alpha = logsumexp(log_alpha[:, None] + log_A, axis=0) + log_B[t]
        log_alpha -= logsumexp(log_alpha)
        probs[t] = np.exp(log_alpha)

    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return probs, entropy


# ---------------------------------------------------------------------------
# 2. Нейросеть Primary: Каузальный TCN + LSTM
# ---------------------------------------------------------------------------

class CausalConv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=self.pad)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        # x: (B, C, T)
        out = self.conv(x)
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        return self.act(self.drop(out) + self.res(x))


class TcnLstmClassifier(nn.Module):
    def __init__(self, input_size: int, tcn_channels: int = 32, hidden_size: int = 48, dropout: float = 0.35):
        super().__init__()
        self.tcn1 = CausalConv1dBlock(input_size, tcn_channels, kernel_size=3, dilation=1, dropout=dropout)
        self.tcn2 = CausalConv1dBlock(tcn_channels, tcn_channels, kernel_size=3, dilation=2, dropout=dropout)
        self.tcn3 = CausalConv1dBlock(tcn_channels, tcn_channels, kernel_size=3, dilation=4, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=tcn_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x):
        # x: (B, T, F) -> TCN ожидает (B, F, T)
        h = x.transpose(1, 2)
        h = self.tcn3(self.tcn2(self.tcn1(h)))
        h = h.transpose(1, 2)
        out, _ = self.lstm(h)
        last_h = self.drop(self.norm(out[:, -1, :]))
        return self.head(last_h)


def build_raw_sequences_and_regime_obs(raw_df: pl.DataFrame, seq_len: int):
    eps = 1e-9
    df = raw_df.sort("ts_utc").with_columns([
        pl.col("ts_msk").dt.date().alias("trade_date"),
        pl.col("ts_utc").dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").alias("ts_utc_sec"),
    ])

    vol_f = pl.col("imoexf_volume").cast(pl.Float64)
    v_mean_30 = vol_f.rolling_mean(30).over("trade_date")
    gk_var = 0.5 * ((pl.col("imoexf_high") / (pl.col("imoexf_low") + eps)).log() ** 2) - (
        2.0 * np.log(2.0) - 1.0
    ) * ((pl.col("imoexf_close") / (pl.col("imoexf_open") + eps)).log() ** 2)

    raw_feat_exprs = [
        (pl.col("imoexf_close") / pl.col("imoexf_open") - 1.0).alias("raw_body_ret"),
        (pl.col("imoexf_high") / (pl.col("imoexf_low") + eps) - 1.0).alias("raw_range"),
        ((pl.col("imoexf_close") - pl.col("imoexf_low")) / (pl.col("imoexf_high") - pl.col("imoexf_low") + eps)).alias("raw_clv"),
        (pl.col("imoexf_close") / pl.col("imoexf_close").shift(1).over("trade_date")).log().alias("raw_ret_1"),
        (vol_f / (v_mean_30 + eps)).alias("raw_rvol_30"),
        gk_var.rolling_mean(30).over("trade_date").clip(lower_bound=0.0).sqrt().alias("_gk_30"),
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
    ret_1_arr = df["raw_ret_1"].fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
    gk_30_arr = df["_gk_30"].fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
    rvol_arr = df["raw_rvol_30"].fill_null(1.0).fill_nan(1.0).to_numpy().astype(np.float64)
    hmm_obs = np.column_stack([ret_1_arr, gk_30_arr, np.log1p(np.maximum(rvol_arr, 0.0))])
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

    return ts_arr, seqs, valid_seq, ret_1_arr, hmm_obs


def predict_nn_batched(model: nn.Module, seqs_s: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    n = len(seqs_s)
    out = np.empty((n, 3), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, 1024):
            xb = torch.from_numpy(seqs_s[start : start + 1024]).to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
            else:
                logits = model(xb)
            out[start : start + 1024] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0.0, out / s, 1.0 / 3.0)


def train_tcn_lstm(
    tr_seqs: np.ndarray,
    tr_y: np.ndarray,
    ev_seqs: np.ndarray,
    ev_y: np.ndarray,
    device: torch.device,
    dropout: float = 0.35,
) -> tuple[np.ndarray, TcnLstmClassifier, RobustScaler]:
    n_tr, t_len, n_f = tr_seqs.shape
    scaler = RobustScaler()
    tr_s = np.clip(scaler.fit_transform(tr_seqs.reshape(-1, n_f)), -10.0, 10.0).reshape(n_tr, t_len, n_f).astype(np.float32)
    ev_s = np.clip(scaler.transform(ev_seqs.reshape(-1, n_f)), -10.0, 10.0).reshape(len(ev_seqs), t_len, n_f).astype(np.float32)

    model = TcnLstmClassifier(input_size=n_f, tcn_channels=32, hidden_size=48, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.6, patience=2)
    crit = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(tr_s)
    y_tr_t = torch.from_numpy(tr_y).long()

    best_loss = float("inf")
    best_state = None

    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, BATCH_SIZE):
            idx_b = perm[start : start + BATCH_SIZE]
            xb = x_tr_t[idx_b].to(device, non_blocking=True)
            yb = y_tr_t[idx_b].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(xb), yb)
            else:
                loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        ev_p = predict_nn_batched(model, ev_s, device)
        ev_ll = float(log_loss(ev_y, ev_p, labels=[0, 1, 2]))
        sched.step(ev_ll)
        if ev_ll < best_loss:
            best_loss = ev_ll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    best_probs = predict_nn_batched(model, ev_s, device)
    return best_probs, model, scaler


# ---------------------------------------------------------------------------
# 3. Вспомогательные метрики и оценка портфеля
# ---------------------------------------------------------------------------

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
    return (
        probs[:, 2] * (cfg["tp"] * vol)
        - probs[:, 0] * (cfg["sl"] * vol + ROUNDTRIP_COST)
        - probs[:, 1] * ROUNDTRIP_COST
    ) * 10000.0


def build_meta_features(
    X_tab: np.ndarray,
    cb_p: np.ndarray,
    nn_p: np.ndarray,
    blend_p: np.ndarray,
    ev_bps: np.ndarray,
    sigma_gk: np.ndarray,
    garch_vol: np.ndarray,
    hmm_probs: np.ndarray,
    hmm_ent: np.ndarray,
) -> np.ndarray:
    eps = 1e-12
    ent_blend = -np.sum(blend_p * np.log(np.clip(blend_p, eps, 1.0)), axis=1)
    p_cond_tp = blend_p[:, 2] / (blend_p[:, 2] + blend_p[:, 0] + eps)
    disagreement = np.abs(cb_p[:, 2] - nn_p[:, 2]) + np.abs(cb_p[:, 0] - nn_p[:, 0])
    garch_gk_ratio = garch_vol / (np.maximum(np.nan_to_num(sigma_gk, nan=1e-4), 1e-5))

    meta_extra = np.column_stack([
        cb_p,
        nn_p,
        blend_p,
        ev_bps,
        ent_blend,
        p_cond_tp,
        disagreement,
        garch_vol,
        garch_gk_ratio,
        hmm_probs,
        hmm_ent,
    ]).astype(np.float32)
    return np.hstack([meta_extra, X_tab])


def meta_extra_feature_names() -> list[str]:
    return [
        "cb_p_sl", "cb_p_to", "cb_p_tp",
        "nn_p_sl", "nn_p_to", "nn_p_tp",
        "bl_p_sl", "bl_p_to", "bl_p_tp",
        "ev_primary_bps", "blend_entropy", "p_cond_tp", "cb_nn_disagreement",
        "garch_vol_1m", "garch_to_gk_ratio",
        "hmm_p_lowvol", "hmm_p_midvol", "hmm_p_highvol", "hmm_entropy",
    ]


def eval_trade_stats(rets: np.ndarray, weights: np.ndarray | None = None) -> str:
    if len(rets) == 0:
        return "Сделок:    0"
    r = rets if weights is None else rets * weights
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.min(cum - peak)) * 100.0
    wins = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    pf = float(wins / losses) if losses > 0 else float("inf")
    wr = float((rets > 0).mean() * 100.0)
    sharpe_tr = float(r.mean() / (r.std() + 1e-12) * np.sqrt(len(r)))
    return (
        f"Сделок: {len(rets):4d} | WR: {wr:5.1f}% | Avg: {r.mean()*10000:+6.2f} б.п. | "
        f"Total: {r.sum()*100:+6.2f}% | PF: {pf:4.2f} | MaxDD: {max_dd:+6.2f}% | t-stat: {sharpe_tr:+5.2f}"
    )


def select_non_overlapping(ts_start: np.ndarray, ts_end: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Оставляет только непересекающиеся по времени сделки (1 слот позиции)."""
    out = np.zeros(len(mask), dtype=bool)
    busy_until = -1
    for i in range(len(mask)):
        if mask[i] and ts_start[i] > busy_until:
            out[i] = True
            busy_until = ts_end[i]
    return out


# ---------------------------------------------------------------------------
# 4. Основной эксперимент по стороне (LONG / SHORT)
# ---------------------------------------------------------------------------

def run_side_experiment(
    side: str,
    ml_df: pl.DataFrame,
    feature_cols: list[str],
    seqs_all: np.ndarray,
    seq_map: dict[int, int],
    raw_ret_all: np.ndarray,
    hmm_obs_all: np.ndarray,
    device: torch.device,
):
    print(f"\n{'=' * 104}")
    print(f"ЭКСПЕРИМЕНТ META-LABELING + TCN-LSTM + GARCH + HMM | СТОРОНА: {side.upper()}")
    print(f"{'=' * 104}")

    cb_p_cfg = dict(CB_PRIMARY_PARAMS)
    cb_m_cfg = dict(CB_META_PARAMS)
    if device.type == "cuda":
        cb_p_cfg["task_type"] = "GPU"
        cb_p_cfg["devices"] = "0"
        cb_m_cfg["task_type"] = "CPU"  # Мета-выборка компактная, CPU стабильнее и быстрее на старте
        cb_m_cfg["thread_count"] = -1
    else:
        cb_p_cfg["task_type"] = "CPU"
        cb_p_cfg["thread_count"] = -1
        cb_m_cfg["task_type"] = "CPU"
        cb_m_cfg["thread_count"] = -1

    X_tab = ml_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_tab = ml_df[f"target_{side}"].to_numpy().astype(np.int32) + 1
    sigma_tab = ml_df["imoexf_vol_gk_60"].to_numpy().astype(np.float64)

    ret_col = f"realized_ret_{side}"
    if ret_col in ml_df.columns:
        realized_ret = ml_df[ret_col].fill_null(0.0).to_numpy().astype(np.float64) - ROUNDTRIP_COST
    else:
        cfg = SIDE_CONFIG[side]
        vol = np.maximum(np.nan_to_num(sigma_tab, nan=cfg["min_sigma"]), cfg["min_sigma"]) * np.sqrt(HORIZON_MINS)
        realized_ret = np.where(y_tab == 2, cfg["tp"] * vol, np.where(y_tab == 0, -(cfg["sl"] * vol + ROUNDTRIP_COST), -ROUNDTRIP_COST))

    ts_start = ml_df["ts_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()
    ts_end = ml_df[f"t_end_{side}_utc"].dt.replace_time_zone(None).cast(pl.Datetime("us")).dt.epoch("s").to_numpy()

    seq_row_idx = np.array([seq_map.get(int(t), -1) for t in ts_start], dtype=np.int64)
    keep = seq_row_idx >= 0
    X_tab = X_tab[keep]
    y_tab = y_tab[keep]
    sigma_tab = sigma_tab[keep]
    realized_ret = realized_ret[keep]
    ts_start = ts_start[keep]
    ts_end = ts_end[keep]
    raw_idx_kept = seq_row_idx[keep]
    seqs = seqs_all[raw_idx_kept]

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

    # --- Уровень 1 + Уровень 2: OOF Primary + каузальные GARCH/HMM ---
    w_nn = W_NN_PRIMARY[side]
    oof_records = []

    for fold_id, (tr_i, val_i) in enumerate(cv_splits, 1):
        # 1a. CatBoost Primary
        cb = CatBoostClassifier(**cb_p_cfg)
        cb.fit(Pool(X_tab[tr_i], y_tab[tr_i]), eval_set=Pool(X_tab[val_i], y_tab[val_i]), early_stopping_rounds=80, verbose=False)
        cb_p = cb.predict_proba(X_tab[val_i])

        # 1b. TCN+LSTM Primary
        nn_p, nn_m, _ = train_tcn_lstm(seqs[tr_i], y_tab[tr_i], seqs[val_i], y_tab[val_i], device=device)
        del nn_m
        if device.type == "cuda":
            torch.cuda.empty_cache()

        bl_p = (1.0 - w_nn) * cb_p + w_nn * nn_p
        ev_bl = probs_to_ev_bps(bl_p, sigma_tab[val_i], side)

        # 2. Каузальные GARCH и HMM (обучаются строго на сыром участке до конца tr_i)
        raw_tr_end = int(raw_idx_kept[tr_i[-1]]) + 1
        raw_val_end = int(raw_idx_kept[val_i[-1]]) + 1
        garch_params = fit_garch11_mle(raw_ret_all[:raw_tr_end])
        garch_full = filter_garch11_causal(raw_ret_all[:raw_val_end], garch_params)
        garch_val = garch_full[raw_idx_kept[val_i]]

        hmm_p_full, hmm_e_full = fit_hmm_and_filter_causal(hmm_obs_all[:raw_tr_end], hmm_obs_all[:raw_val_end], n_states=3)
        hmm_p_val = hmm_p_full[raw_idx_kept[val_i]]
        hmm_e_val = hmm_e_full[raw_idx_kept[val_i]]

        X_meta_val = build_meta_features(
            X_tab[val_i], cb_p, nn_p, bl_p, ev_bl, sigma_tab[val_i], garch_val, hmm_p_val, hmm_e_val
        )

        oof_records.append({
            "fold": np.full(len(val_i), fold_id, dtype=np.int32),
            "ts_start": ts_start[val_i],
            "ts_end": ts_end[val_i],
            "y_tab": y_tab[val_i],
            "ret": realized_ret[val_i],
            "cb_p": cb_p,
            "nn_p": nn_p,
            "bl_p": bl_p,
            "ev_bl": ev_bl,
            "garch_vol": garch_val,
            "hmm_p": hmm_p_val,
            "X_meta": X_meta_val,
        })

    # Сборка OOF
    oof_fold = np.concatenate([r["fold"] for r in oof_records])
    oof_ts_s = np.concatenate([r["ts_start"] for r in oof_records])
    oof_ts_e = np.concatenate([r["ts_end"] for r in oof_records])
    oof_y = np.concatenate([r["y_tab"] for r in oof_records])
    oof_ret = np.concatenate([r["ret"] for r in oof_records])
    oof_cb = np.vstack([r["cb_p"] for r in oof_records])
    oof_nn = np.vstack([r["nn_p"] for r in oof_records])
    oof_bl = np.vstack([r["bl_p"] for r in oof_records])
    oof_ev = np.concatenate([r["ev_bl"] for r in oof_records])
    oof_garch = np.concatenate([r["garch_vol"] for r in oof_records])
    oof_hmm = np.vstack([r["hmm_p"] for r in oof_records])
    oof_X_meta = np.vstack([r["X_meta"] for r in oof_records])

    print("\n[1] PRIMARY МОДЕЛИ НА PURGED WALK-FORWARD OOF:")
    print(f"  CatBoost  -> LogLoss: {log_loss(oof_y, oof_cb, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(oof_y, oof_cb):.4f}")
    print(f"  TCN+LSTM  -> LogLoss: {log_loss(oof_y, oof_nn, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(oof_y, oof_nn):.4f}")
    print(f"  Blend     -> LogLoss: {log_loss(oof_y, oof_bl, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(oof_y, oof_bl):.4f}")

    # Диагностика по режимам HMM и квартилям GARCH на сигналах Primary
    cand_oof = oof_ev >= PRIMARY_EV_THR_BPS
    print(f"\n[2] РЕЖИМНАЯ ДИАГНОСТИКА OOF (сигналы Primary EV >= {PRIMARY_EV_THR_BPS:+.1f} б.п., всего {cand_oof.sum()}):")
    hmm_state = np.argmax(oof_hmm, axis=1)
    for st, label in [(0, "LowVol"), (1, "MidVol"), (2, "HighVol")]:
        m = select_non_overlapping(oof_ts_s, oof_ts_e, cand_oof & (hmm_state == st))
        print(f"  HMM State {st} ({label:<7s}) -> {eval_trade_stats(oof_ret[m])}")

    qs = np.quantile(oof_garch[cand_oof], [0.0, 0.25, 0.5, 0.75, 1.0]) if cand_oof.any() else [0, 0, 0, 0, 0]
    for qi in range(4):
        lo_q, hi_q = qs[qi], qs[qi + 1] + (1e-9 if qi == 3 else 0.0)
        m = select_non_overlapping(oof_ts_s, oof_ts_e, cand_oof & (oof_garch >= lo_q) & (oof_garch < hi_q))
        print(f"  GARCH Q{qi+1} [{lo_q*10000:4.1f}..{hi_q*10000:4.1f} б.п.] -> {eval_trade_stats(oof_ret[m])}")

    # --- Уровень 3: Вложенный Walk-Forward Meta-Labeling по OOF (фолды 2..5) ---
    oof_y_meta = (oof_ret > 0.0).astype(np.int32)
    meta_oof_probs = np.full(len(oof_y), np.nan, dtype=np.float64)

    for mf in range(2, N_CV_SPLITS + 1):
        val_mask = (oof_fold == mf) & cand_oof
        if val_mask.sum() < 5:
            continue
        first_val_ts = oof_ts_s[val_mask][0]
        tr_mask = (oof_fold < mf) & cand_oof & (oof_ts_e < (first_val_ts - embargo_sec))
        if tr_mask.sum() < 30 or len(np.unique(oof_y_meta[tr_mask])) < 2:
            continue

        meta_clf = CatBoostClassifier(**cb_m_cfg)
        meta_clf.fit(Pool(oof_X_meta[tr_mask], oof_y_meta[tr_mask]), verbose=False)
        meta_oof_probs[val_mask] = meta_clf.predict_proba(oof_X_meta[val_mask])[:, 1]

    valid_meta_oof = ~np.isnan(meta_oof_probs)
    print(f"\n[3] META-LABELING НА СТРОГОМ ВЛОЖЕННОМ OOF (фолды 2..{N_CV_SPLITS}, кандидатов: {valid_meta_oof.sum()}):")
    if valid_meta_oof.sum() >= 20 and len(np.unique(oof_y_meta[valid_meta_oof])) == 2:
        ym = oof_y_meta[valid_meta_oof]
        pm = meta_oof_probs[valid_meta_oof]
        print(
            f"  Meta ROC-AUC: {roc_auc_score(ym, pm):.4f} | PR-AUC: {average_precision_score(ym, pm):.4f} | "
            f"Brier: {brier_score_loss(ym, pm):.4f} | Base PosRate: {ym.mean()*100:.1f}%"
        )
        base_m = select_non_overlapping(oof_ts_s, oof_ts_e, valid_meta_oof)
        print(f"  Primary Only (EV>={PRIMARY_EV_THR_BPS:+.1f})  -> {eval_trade_stats(oof_ret[base_m])}")
        for thr in META_THRESHOLDS:
            m_f = select_non_overlapping(oof_ts_s, oof_ts_e, valid_meta_oof & (meta_oof_probs >= thr))
            preds_bin = (pm >= thr).astype(int)
            prec = precision_score(ym, preds_bin, zero_division=0)
            rec = recall_score(ym, preds_bin, zero_division=0)
            f1 = f1_score(ym, preds_bin, zero_division=0)
            print(f"  Meta >= {thr:.2f} (P={prec:.2f}/R={rec:.2f}/F1={f1:.2f}) -> {eval_trade_stats(oof_ret[m_f])}")

        # Continuous bet sizing: вес = clip((p - 0.45) / 0.25, 0, 1)
        m_sz = select_non_overlapping(oof_ts_s, oof_ts_e, valid_meta_oof & (meta_oof_probs >= 0.45))
        w_sz = np.clip((meta_oof_probs[m_sz] - 0.45) / 0.25, 0.1, 1.0)
        print(f"  Meta-Sizing (p>=0.45) -> {eval_trade_stats(oof_ret[m_sz], weights=w_sz)}")

    # --- Финальное обучение Primary + Meta на Dev -> оценка на Holdout ---
    cb_fin = CatBoostClassifier(**cb_p_cfg)
    cb_fin.fit(Pool(X_tab[dev_idx], y_tab[dev_idx]), verbose=False)
    te_cb = cb_fin.predict_proba(X_tab[test_idx])

    val_tail = int(len(dev_idx) * 0.85)
    _, nn_fin, nn_scaler = train_tcn_lstm(
        seqs[dev_idx[:val_tail]], y_tab[dev_idx[:val_tail]],
        seqs[dev_idx[val_tail:]], y_tab[dev_idx[val_tail:]],
        device=device,
    )
    n_te, t_len, n_f = seqs[test_idx].shape
    te_seqs_s = np.clip(nn_scaler.transform(seqs[test_idx].reshape(-1, n_f)), -10.0, 10.0).reshape(n_te, t_len, n_f).astype(np.float32)
    te_nn = predict_nn_batched(nn_fin, te_seqs_s, device)
    del nn_fin
    if device.type == "cuda":
        torch.cuda.empty_cache()

    te_bl = (1.0 - w_nn) * te_cb + w_nn * te_nn
    te_ev = probs_to_ev_bps(te_bl, sigma_tab[test_idx], side)

    raw_dev_end = int(raw_idx_kept[dev_idx[-1]]) + 1
    garch_fin_params = fit_garch11_mle(raw_ret_all[:raw_dev_end])
    garch_all_fin = filter_garch11_causal(raw_ret_all, garch_fin_params)
    te_garch = garch_all_fin[raw_idx_kept[test_idx]]

    hmm_p_all_fin, hmm_e_all_fin = fit_hmm_and_filter_causal(hmm_obs_all[:raw_dev_end], hmm_obs_all, n_states=3)
    te_hmm_p = hmm_p_all_fin[raw_idx_kept[test_idx]]
    te_hmm_e = hmm_e_all_fin[raw_idx_kept[test_idx]]

    te_X_meta = build_meta_features(
        X_tab[test_idx], te_cb, te_nn, te_bl, te_ev, sigma_tab[test_idx], te_garch, te_hmm_p, te_hmm_e
    )

    # Обучаем финальную Meta-модель на всех OOF-кандидатах
    meta_fin = CatBoostClassifier(**cb_m_cfg)
    meta_fin.fit(Pool(oof_X_meta[cand_oof], oof_y_meta[cand_oof]), verbose=False)
    te_meta_p = meta_fin.predict_proba(te_X_meta)[:, 1]

    te_y = y_tab[test_idx]
    te_ret = realized_ret[test_idx]
    te_ts_s = ts_start[test_idx]
    te_ts_e = ts_end[test_idx]
    cand_te = te_ev >= PRIMARY_EV_THR_BPS
    te_y_meta = (te_ret > 0.0).astype(np.int32)

    print(f"\n[4] HOLDOUT TEST ({side.upper()}):")
    print(f"  Primary CB       -> LogLoss: {log_loss(te_y, te_cb, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(te_y, te_cb):.4f}")
    print(f"  Primary TCN+LSTM -> LogLoss: {log_loss(te_y, te_nn, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(te_y, te_nn):.4f}")
    print(f"  Primary Blend    -> LogLoss: {log_loss(te_y, te_bl, labels=[0,1,2]):.4f} | DirAUC: {directional_auc(te_y, te_bl):.4f}")

    if cand_te.sum() >= 10 and len(np.unique(te_y_meta[cand_te])) == 2:
        ym_t = te_y_meta[cand_te]
        pm_t = te_meta_p[cand_te]
        print(
            f"  Meta Holdout ROC-AUC: {roc_auc_score(ym_t, pm_t):.4f} | "
            f"PR-AUC: {average_precision_score(ym_t, pm_t):.4f} | Brier: {brier_score_loss(ym_t, pm_t):.4f}"
        )
        m_base_te = select_non_overlapping(te_ts_s, te_ts_e, cand_te)
        print(f"  Primary Only (EV>={PRIMARY_EV_THR_BPS:+.1f})  -> {eval_trade_stats(te_ret[m_base_te])}")
        for thr in META_THRESHOLDS:
            m_f = select_non_overlapping(te_ts_s, te_ts_e, cand_te & (te_meta_p >= thr))
            preds_bin = (pm_t >= thr).astype(int)
            prec = precision_score(ym_t, preds_bin, zero_division=0)
            rec = recall_score(ym_t, preds_bin, zero_division=0)
            f1 = f1_score(ym_t, preds_bin, zero_division=0)
            print(f"  Meta >= {thr:.2f} (P={prec:.2f}/R={rec:.2f}/F1={f1:.2f}) -> {eval_trade_stats(te_ret[m_f])}")

        m_sz_te = select_non_overlapping(te_ts_s, te_ts_e, cand_te & (te_meta_p >= 0.45))
        w_sz_te = np.clip((te_meta_p[m_sz_te] - 0.45) / 0.25, 0.1, 1.0)
        print(f"  Meta-Sizing (p>=0.45) -> {eval_trade_stats(te_ret[m_sz_te], weights=w_sz_te)}")

    # Топ-12 признаков Meta-модели
    all_meta_names = meta_extra_feature_names() + feature_cols
    imps = meta_fin.get_feature_importance()
    top_idx = np.argsort(imps)[::-1][:12]
    print("\n[5] ТОП-12 ПРИЗНАКОВ META-МОДЕЛИ:")
    for rank, fi in enumerate(top_idx, 1):
        print(f"  {rank:2d}. {all_meta_names[fi]:<28s}: {imps[fi]:6.2f}")

    # Сохраняем артефакты для возможного прогона в NautilusTrader
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "ts_utc_sec": oof_ts_s,
        "ev_primary_bps": oof_ev,
        "meta_prob": meta_oof_probs,
        "garch_vol": oof_garch,
        "hmm_state": hmm_state,
    }).write_parquet(OUT_DIR / f"meta_oof_{side}.parquet")

    pl.DataFrame({
        "ts_utc_sec": te_ts_s,
        "ev_primary_bps": te_ev,
        "meta_prob": te_meta_p,
        "garch_vol": te_garch,
        "hmm_state": np.argmax(te_hmm_p, axis=1),
    }).write_parquet(OUT_DIR / f"meta_holdout_{side}.parquet")


def main():
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ml_df = pl.read_parquet(ML_DATASET_FILE).sort("ts_utc")
    raw_df = pl.read_parquet(RAW_DATASET_FILE).sort("ts_utc")
    feature_cols = [c for c in ml_df.columns if c not in META_COLS]

    ts_seq, seqs_all, valid_seq_all, raw_ret_all, hmm_obs_all = build_raw_sequences_and_regime_obs(raw_df, SEQ_LEN)
    seq_map = {int(ts): i for i, ts in enumerate(ts_seq) if valid_seq_all[i]}

    for side in ["long", "short"]:
        run_side_experiment(side, ml_df, feature_cols, seqs_all, seq_map, raw_ret_all, hmm_obs_all, device)


if __name__ == "__main__":
    main()