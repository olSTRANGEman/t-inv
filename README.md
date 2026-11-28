# IMOEXF Algorithmic Trading (ML + NautilusTrader)

Внутридневная ML-стратегия и событийный бэктест-пайплайн для вечного фьючерса на индекс Мосбиржи (**`IMOEXF`**) с интеграцией **T-Invest API** и **MOEX ISS**.

> Подробное описание идеи, архитектуры, негативных результатов и выводов для резюме: [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

## Ключевые особенности
- **Anti-leakage пайплайн:** 5-fold Purged Walk-Forward CV с 24-часовым эмбарго + слепой 20% `Holdout` (`2026-06 — 2026-11`). Все окна/лаги изолированы внутри торгового дня, учтены дневной (`14:00–14:05`) и вечерний (`18:50–19:05`) клиринги.
- **Декомпозированный ансамбль на GPU:** раздельное предсказание направления `TP vs SL` (`CatBoost GPU + LightGBM + XGBoost CUDA + PyTorch GRU CUDA`) и вероятности касания барьеров (`Touch vs Timeout`) с вложенной `Platt`-калибровкой и скорингом `EV` в б.п.
- **Реалистичный симулятор `NautilusTrader`:** исполнение на `1m` барах (в том числе для `5m` сигналов), шаг цены `0.50`, комиссии `MakerTakerFeeModel`, стохастическое проскальзывание (`prob_slippage=0.5`), пассивный лимитный вход на откате, `TP/SL` и принудительное закрытие до вечернего клиринга.

## Результаты бэктеста (с комиссией `4 б.п.` и `slip=0.5`)
| Режим | Сплит | Сделок | WinRate | Avg (б.п.) | Total | PF | MaxDD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1m` (`LONG`, `H=60m`) | `OOF` | 37 | 45.9% | +4.38 | +1.62% | **1.17** | -4.68% |
| `1m` (`LONG`, `H=60m`) | `Holdout` | 28 | 53.6% | +12.62 | +3.53% | **1.35** | -3.45% |
| `5m` (`L+S`, `H=180m`) | `OOF` | 46 | 47.8% | +2.46 | +1.13% | **1.12** | -3.92% |
| `5m` (`L+S`, `H=180m`) | `Holdout` | 21 | 76.2% | +29.96 | +6.29% | **2.40** | -3.20% |

![Holdout 5m Equity Curve](reports/backtest_5m_holdout_both.png)

## Структура репозитория
```text
├── docs/
│   └── PROJECT_OVERVIEW.md          # Полная документация проекта и ML-экспериментов
├── src/
│   ├── data/
│   │   ├── download_raw.py          # Загрузка 1m свечей (T-Invest API) и спота (MOEX ISS)
│   │   ├── build_dataset.py         # Сборка синхронизированного 1m OHLCV-датасета
│   │   ├── dataset_features.py      # 1m признаки и Triple-Barrier разметка (Numba)
│   │   └── build_5m_dataset.py      # Агрегация 1m->5m, признаки и разметка 180m
│   ├── models/
│   │   ├── train_gbdt_ensemble.py   # GPU-обучение 1m ансамбля (CB+LGB+XGB+GRU + Platt)
│   │   └── train_gbdt_ensemble_5m.py# GPU-обучение 5m ансамбля + пофолдовый контроль PF
│   └── backtest/
│       └── backtest_gbdt_limit.py   # Событийный симулятор NautilusTrader (1m и 5m)
├── experiments/                     # Исследовательские скрипты и абляции
└── reports/                         # Графики эквити (PNG) и журналы сделок (CSV)
```

## Быстрый старт
```bash
# 1. Сборка 5m датасета и обучение ансамбля на GPU
.venv/bin/python src/data/build_5m_dataset.py
.venv/bin/python src/models/train_gbdt_ensemble_5m.py

# 2. Запуск бэктеста в NautilusTrader (гибридный 5m режим на 1m барах)
.venv/bin/python src/backtest/backtest_gbdt_limit.py --freq 5m --split holdout --side both \
  --ev-threshold 0.0 --pullback-long 0.05 --pullback-short 0.0 \
  --use-calibrated --use-lowvol-filter --monthly --save-report
```

## Стек
`Python 3.12` · `Polars` · `Numba` · `CatBoost` · `LightGBM` · `XGBoost` · `PyTorch` · `Scikit-learn` · `NautilusTrader` · `T-Invest API`
