#!/usr/bin/env python3
"""
Correlation + next-day prediction for 10 large caps vs the S&P 500 (SPY proxy),
using daily bars from Alpha Vantage (TIME_SERIES_DAILY, compact). Statistics use the
latest 100 bars; the forecast models use every bar merged from the cache.

Usage:
    export ALPHAVANTAGE_API_KEY=your_key
    python3 market_analysis.py                      # real data
    python3 market_analysis.py --synthetic          # pipeline test, no API calls
    python3 market_analysis.py --symbols NVDA,MSFT,AAPL,AMZN,GOOGL,META,AVGO,TSLA,AMD,ORCL

Outputs go to ./output/: summary.csv, correlation_matrix.csv, predictions.csv,
model_comparison.csv, forecast_history.csv, charts (png).
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BENCH = "SPY"  # ETF proxy for the S&P 500 (the index endpoint is premium)
DEFAULT_SYMBOLS = "NVDA,MSFT,AAPL,AMZN,GOOGL,META,AVGO,TSLA,AMD,ORCL"
N_POINTS = 100        # window for the correlation/beta statistics and charts
MAX_HISTORY = 756     # cap (~3 years) on the history the forecast models train on
MIN_TRAIN = 60
# Headline forecast: the average SPY daily log return, pulled toward a long-run
# equity drift. The prior counts as DRIFT_WEIGHT days of observations, so one
# weak or strong stretch cannot swing the forecast far from the long-run drift.
DRIFT = np.log(1.07) / 252   # ~7% a year
DRIFT_WEIGHT = 250
HEADLINE_MODEL = "drift_shrunk_mean"
URL = "https://www.alphavantage.co/query"

INK = "#1f2933"
MUTED = "#6b7785"
GRID = "#e4e7eb"
BLUE = "#2f6db5"
ORANGE = "#d9822b"


# ----------------------------------------------------------------------------- data
def migrate_cache_layout(cache_dir: Path) -> None:
    """Move legacy SYMBOL_YYYY-MM-DD.json files into date folders."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for legacy in cache_dir.glob("*_*.json"):
        symbol, separator, collection_date = legacy.stem.rpartition("_")
        if not separator or not symbol or not collection_date:
            continue
        try:
            dt.date.fromisoformat(collection_date)
        except ValueError:
            continue
        date_dir = cache_dir / collection_date
        date_dir.mkdir(parents=True, exist_ok=True)
        legacy.replace(date_dir / f"{symbol}.json")


def fetch_daily(symbol: str, key: str, cache_dir: Path) -> pd.Series:
    """Latest 100 daily closes (raw, as traded). Cached by collection date."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    collection_date = dt.date.today().isoformat()
    date_dir = cache_dir / collection_date
    date_dir.mkdir(parents=True, exist_ok=True)
    cache = date_dir / f"{symbol}.json"

    # Read legacy files while existing caches are migrated to date folders.
    legacy_cache = cache_dir / f"{symbol}_{collection_date}.json"
    if not cache.exists() and legacy_cache.exists():
        legacy_cache.replace(cache)

    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        r = requests.get(
            URL,
            params={
                "function": "TIME_SERIES_DAILY",
                "symbol": symbol,
                "outputsize": "compact",
                "apikey": key,
            },
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        if "Time Series (Daily)" not in data:
            msg = data.get("Error Message") or data.get("Note") or data.get("Information") or str(data)[:200]
            raise RuntimeError(f"{symbol}: {msg}")
        data["Time Series (Daily)"] = dict(sorted(data["Time Series (Daily)"].items(), reverse=True))
        cache.write_text(json.dumps(data, indent=2))
    ts = data["Time Series (Daily)"]
    ts = dict(sorted(ts.items(), reverse=True))
    s = pd.Series({pd.Timestamp(d): float(v["4. close"]) for d, v in ts.items()}).sort_index()
    return s.rename(symbol)


def synthetic_prices(symbols, n=N_POINTS, seed=7) -> pd.DataFrame:
    """Fake correlated prices so the pipeline can be tested offline."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    mkt = rng.normal(0.0004, 0.009, n)
    out = {BENCH: 450 * np.exp(np.cumsum(mkt))}
    for s in symbols:
        beta = rng.uniform(0.6, 1.8)
        idio = rng.normal(0, rng.uniform(0.008, 0.02), n)
        out[s] = 100 * np.exp(np.cumsum(beta * mkt + idio))
    return pd.DataFrame(out, index=idx)


def load_cached_closes(cache_dir: Path, symbol: str) -> pd.Series:
    """Every close for `symbol` across all collection-date folders, sorted by date.

    Folders are read oldest first, so a newer download wins for any date it repeats.
    """
    closes = {}
    for cache in sorted(cache_dir.glob(f"*/{symbol}.json")):
        try:
            data = json.loads(cache.read_text())
            for date_text, values in data.get("Time Series (Daily)", {}).items():
                closes[pd.Timestamp(date_text)] = float(values["4. close"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return pd.Series(closes, dtype=float, name=symbol).sort_index()


def load_prices(symbols, key, sleep, cache_dir) -> pd.DataFrame:
    """Fetch today's bars, then return the full history merged from every cached day.

    Each daily download only holds 100 bars; merging the cache adds one bar per run.
    """
    all_symbols = [BENCH] + list(symbols)
    for i, sym in enumerate(all_symbols):
        bars = fetch_daily(sym, key, cache_dir)
        print(f"  fetched {sym} ({len(bars)} bars)")
        if i < len(symbols):
            time.sleep(sleep)
    cols = [load_cached_closes(cache_dir, sym) for sym in all_symbols]
    return pd.concat(cols, axis=1).dropna().tail(MAX_HISTORY)


# ----------------------------------------------------------------------------- analysis
def correlation_table(rets: pd.DataFrame) -> pd.DataFrame:
    stocks = [c for c in rets.columns if c != BENCH]
    mkt = rets[BENCH]
    rows = []
    for s in stocks:
        corr = rets[s].corr(mkt)
        beta = rets[s].cov(mkt) / mkt.var()
        rows.append(
            {
                "symbol": s,
                "corr_with_SPY": corr,
                "beta": beta,
                "R2": corr**2,
                "ann_vol": rets[s].std() * np.sqrt(252),
                # does today's move in the stock say anything about SPY tomorrow?
                "corr_stock_t_vs_SPY_t+1": rets[s].corr(mkt.shift(-1)),
                "total_return_%": (np.exp(rets[s].sum()) - 1) * 100,
            }
        )
    return pd.DataFrame(rows).set_index("symbol").sort_values("corr_with_SPY", ascending=False)


def drift_shrunk_mean(past_returns) -> float:
    """Headline forecast: the past average return, shrunk toward the long-run drift."""
    past = np.asarray(past_returns, dtype=float)
    return float((past.sum() + DRIFT_WEIGHT * DRIFT) / (len(past) + DRIFT_WEIGHT))


def ridge_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))


# column in the walk-forward results -> name in the comparison table
FORECAST_COLUMNS = {
    "predicted": f"{HEADLINE_MODEL} (headline)",
    "ridge": "ridge (challenger)",
    "baseline": "expanding_mean",
    "zero": "zero (random walk)",
}


def walk_forward(rets: pd.DataFrame):
    """Predict SPY's NEXT-day log return, refitting every day on the past only.

    predicted = headline drift-shrunk mean; ridge = ridge on today's returns of the
    stocks + SPY (challenger); baseline = plain expanding mean; zero = random walk.
    """
    X = rets.copy()
    y = rets[BENCH].shift(-1)
    data = pd.concat([X, y.rename("target")], axis=1).dropna()
    Xv, yv = data.drop(columns="target").values, data["target"].values
    rows, dates = [], []
    for i in range(MIN_TRAIN, len(data)):
        ridge = ridge_model().fit(Xv[:i], yv[:i])
        rows.append({
            "predicted": drift_shrunk_mean(yv[:i]),
            "ridge": ridge.predict(Xv[i : i + 1])[0],
            "baseline": yv[:i].mean(),
            "zero": 0.0,
        })
        dates.append(data.index[i])
    res = pd.DataFrame(rows, index=dates)
    res["actual"] = yv[MIN_TRAIN:]
    # final models on everything -> forecasts for the next trading day
    next_pred = drift_shrunk_mean(rets[BENCH].values)
    final = ridge_model().fit(Xv, yv)
    ridge_pred = final.predict(rets.iloc[[-1]].values)[0]
    coefs = pd.Series(
        final[-1].coef_ / final[0].scale_, index=rets.columns, name="ridge_coef"
    ).sort_values(key=np.abs, ascending=False)
    return res, next_pred, ridge_pred, coefs, final[-1].alpha_


def model_comparison(res: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample error and direction scores for every forecast model, best RMSE first."""
    actual = res["actual"]
    rows = []
    for column, name in FORECAST_COLUMNS.items():
        pred = res[column]
        err = actual - pred
        calls = pred != 0  # a forecast of exactly 0 makes no direction call
        hits = int((np.sign(pred[calls]) == np.sign(actual[calls])).sum())
        n_calls = int(calls.sum())
        rows.append({
            "model": name,
            "test_days": len(res),
            "rmse_pct": float(np.sqrt(np.mean(err**2)) * 100),
            "mae_pct": float(np.mean(np.abs(err)) * 100),
            "directional_accuracy": hits / n_calls if n_calls else np.nan,
            "binom_p_vs_coinflip": binomtest(hits, n_calls, 0.5).pvalue if n_calls else np.nan,
            "corr_pred_vs_actual": float(pred.corr(actual)) if pred.std() > 0 else np.nan,
            "share_rise_calls": float((pred > 0).mean()),
        })
    return pd.DataFrame(rows).set_index("model").sort_values("rmse_pct")


def score(res: pd.DataFrame) -> dict:
    """Headline-model metrics, plus RMSE of the other models for the history file."""
    rmse = lambda p: float(np.sqrt(np.mean((res["actual"] - p) ** 2)))
    hits = int((np.sign(res["predicted"]) == np.sign(res["actual"])).sum())
    n = len(res)
    return {
        "test_days": n,
        "rmse_model": rmse(res["predicted"]),
        "rmse_baseline": rmse(res["baseline"]),
        "rmse_ridge": rmse(res["ridge"]),
        "rmse_zero": rmse(res["zero"]),
        "directional_accuracy": hits / n,
        "binom_p_vs_coinflip": binomtest(hits, n, 0.5).pvalue,
        "corr_pred_vs_actual": float(res["predicted"].corr(res["actual"])),
    }


def is_market_holiday(date: dt.date) -> bool:
    """True on NYSE full-day holidays, when the optional `holidays` package is installed."""
    try:
        import holidays
    except ImportError:
        return False
    return date in holidays.financial_holidays("NYSE", years=date.year)


def next_trading_day(date: dt.date) -> dt.date:
    """Best guess at the next session. Scoring later replaces it with the observed date."""
    target = date + dt.timedelta(days=1)
    while target.weekday() >= 5 or is_market_holiday(target):
        target += dt.timedelta(days=1)
    return target


def find_spy_actual(
    cache_dir: Path, base_date: dt.date
) -> tuple[dt.date | None, float | None, float | None, float | None]:
    """SPY's move from the last close on or before `base_date` to the next close after it.

    Uses the sessions that actually traded, so market holidays need no calendar.
    Returns (target_date, prior_close, target_close, actual_pct), or all None if
    the next session has not been observed yet.
    """
    closes = load_cached_closes(cache_dir, BENCH)
    base = pd.Timestamp(base_date)
    earlier = closes[closes.index <= base]
    later = closes[closes.index > base]
    if earlier.empty or later.empty:
        return None, None, None, None
    prior_close = float(earlier.iloc[-1])
    target_close = float(later.iloc[0])
    actual_pct = (target_close / prior_close - 1) * 100
    return later.index[0].date(), prior_close, target_close, actual_pct


def scoring_base_date(recorded: pd.Series) -> dt.date | None:
    """The date whose close a forecast row was made from."""
    through = recorded.get("data_through_date")
    if not pd.isna(through):
        return dt.date.fromisoformat(str(through))
    # Legacy rows only have the target date: score from the session before it.
    target = recorded.get("forecast_for_date")
    if not pd.isna(target):
        return dt.date.fromisoformat(str(target)) - dt.timedelta(days=1)
    return None


def save_forecast_history(
    out: Path,
    prices: pd.DataFrame,
    next_pred: float,
    alpha: float,
    sc: dict,
    synthetic: bool,
    ridge_pred: float | None = None,
) -> None:
    """Append or replace today's forecasts and update target-day results.

    next_day_forecast_pct is the headline model named in forecast_model; the ridge
    challenger is recorded and scored alongside it in the ridge_* columns.
    """
    path = out / "forecast_history.csv"
    data_through = prices.index[-1].date()
    target_date = next_trading_day(data_through)
    prior_close, target_close, actual_pct = None, None, None
    if not synthetic:
        observed, prior_close, target_close, actual_pct = find_spy_actual(out / "cache", data_through)
        target_date = observed or target_date
    forecast_pct = next_pred * 100
    ridge_pct = None if ridge_pred is None else ridge_pred * 100
    row = {
        "run_date": dt.date.today().isoformat(),
        "run_mode": "synthetic" if synthetic else "real",
        "data_through_date": data_through.isoformat(),
        "forecast_for_date": target_date.isoformat(),
        "forecast_model": HEADLINE_MODEL,
        "next_day_forecast_pct": forecast_pct,
        "forecast_direction": "rise" if forecast_pct > 0 else "fall",
        "ridge_forecast_pct": ridge_pct,
        "actual_return_pct": actual_pct,
        "actual_direction": "rise" if actual_pct is not None and actual_pct > 0
                           else "fall" if actual_pct is not None else "pending",
        "direction_correct": pd.NA if actual_pct is None
                             else actual_pct * forecast_pct > 0,
        "ridge_direction_correct": pd.NA if actual_pct is None or ridge_pct is None
                                   else actual_pct * ridge_pct > 0,
        "prior_close": prior_close,
        "target_close": target_close,
        "ridge_alpha": alpha,
        "test_days": sc["test_days"],
        "rmse_model": sc["rmse_model"],
        "rmse_baseline": sc["rmse_baseline"],
        "rmse_ridge": sc.get("rmse_ridge"),
        "rmse_zero": sc.get("rmse_zero"),
        "directional_accuracy": sc["directional_accuracy"],
        "binom_p_vs_coinflip": sc["binom_p_vs_coinflip"],
        "corr_pred_vs_actual": sc["corr_pred_vs_actual"],
    }
    if path.exists():
        history = pd.read_csv(path)
        history = history[~((history["run_date"].astype(str) == row["run_date"]) &
                            (history["run_mode"].astype(str) == row["run_mode"]))]
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    else:
        history = pd.DataFrame([row])

    for column in ("forecast_for_date", "data_through_date", "forecast_model", "ridge_forecast_pct"):
        if column not in history.columns:
            history[column] = pd.NA
    # Rows written before the headline model existed were ridge forecasts.
    legacy = history["forecast_model"].isna()
    history["ridge_forecast_pct"] = history["ridge_forecast_pct"].astype(float)
    history.loc[legacy, "ridge_forecast_pct"] = history.loc[legacy, "next_day_forecast_pct"].astype(float)
    history["forecast_model"] = history["forecast_model"].astype(object)
    history.loc[legacy, "forecast_model"] = "ridge"

    def normalize_direction_correct(value: object) -> object:
        if pd.isna(value):
            return pd.NA
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("", "pending"):
                return pd.NA
            if normalized in ("true", "false"):
                return normalized == "true"
        elif isinstance(value, (bool, np.bool_)):
            return bool(value)
        elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            # concat with rows that lack the column upcasts booleans to 0.0 / 1.0
            return bool(value)
        raise ValueError(f"Unexpected direction_correct value: {value!r}")

    for column in ("direction_correct", "ridge_direction_correct"):
        values = history[column] if column in history.columns else [pd.NA] * len(history)
        history[column] = pd.Series(
            [normalize_direction_correct(value) for value in values],
            index=history.index,
            dtype="boolean",
        )
    for i, recorded in history.iterrows():
        # Synthetic forecasts are made from fake prices; scoring them against real SPY is meaningless.
        if str(recorded.get("run_mode")) == "synthetic":
            continue
        base_date = scoring_base_date(recorded)
        if base_date is None:
            continue
        target_date, prior_close, target_close, actual_pct = find_spy_actual(out / "cache", base_date)
        if actual_pct is None:
            continue
        forecast_pct = float(recorded["next_day_forecast_pct"])
        history.at[i, "forecast_for_date"] = target_date.isoformat()
        history.at[i, "actual_return_pct"] = actual_pct
        history.at[i, "actual_direction"] = "rise" if actual_pct > 0 else "fall"
        history.at[i, "direction_correct"] = actual_pct * forecast_pct > 0
        ridge_pct = history.at[i, "ridge_forecast_pct"]
        if not pd.isna(ridge_pct):
            history.at[i, "ridge_direction_correct"] = actual_pct * float(ridge_pct) > 0
        history.at[i, "prior_close"] = prior_close
        history.at[i, "target_close"] = target_close

    history = history.sort_values(["run_date", "run_mode"])
    history.to_csv(path, index=False, float_format="%.6f")


# ----------------------------------------------------------------------------- charts
def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def chart_heatmap(corr: pd.DataFrame, path: Path):
    order = corr[BENCH].drop(BENCH).sort_values(ascending=False).index.tolist()
    cols = [BENCH] + order
    m = corr.loc[cols, cols]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else INK)
    ax.set_title("Daily-return correlations (last 100 trading days)", loc="left", color=INK, fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_beta(table: pd.DataFrame, path: Path):
    t = table.sort_values("beta")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(t.index, t["beta"], color=BLUE, height=0.6)
    ax.axvline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.text(1.01, -0.7, "market (β = 1)", color=MUTED, fontsize=8)
    for y, (b, c) in enumerate(zip(t["beta"], t["corr_with_SPY"])):
        ax.text(b + 0.02, y, f"β {b:.2f} · ρ {c:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, t["beta"].max() * 1.3)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_title("Beta to the S&P (SPY) and correlation, last 100 days", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_pred(res: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(0, color=GRID, linewidth=1)
    ax.plot(res.index, res["actual"] * 100, color=MUTED, linewidth=1.5, label="actual")
    ax.plot(res.index, res["ridge"] * 100, color=BLUE, linewidth=1.2, label="ridge (challenger)")
    ax.plot(res.index, res["predicted"] * 100, color=ORANGE, linewidth=2,
            label=f"{HEADLINE_MODEL} (headline)")
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK, ncols=3)
    style(ax)
    ax.set_ylabel("next-day SPY log return (%)", color=MUTED, fontsize=9)
    ax.set_title("Walk-forward prediction vs actual (out-of-sample days only)", loc="left", color=INK, fontsize=12)
    ax.set_xlim(res.index[0], res.index[-1] + pd.Timedelta(days=2))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=DEFAULT_SYMBOLS, help="comma-separated, 10 large caps")
    ap.add_argument("--synthetic", action="store_true", help="offline test with fake data")
    ap.add_argument("--sleep", type=float, default=15.0, help="seconds between API calls (rate limits)")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    if args.synthetic:
        print("Using SYNTHETIC data (pipeline test only; numbers are meaningless).")
        history = synthetic_prices(symbols)
    else:
        key = os.environ.get("ALPHAVANTAGE_API_KEY")
        if not key:
            sys.exit("Set ALPHAVANTAGE_API_KEY (free key: https://www.alphavantage.co/support/#api-key)")
        print("Fetching daily bars from Alpha Vantage...")
        migrate_cache_layout(out / "cache")
        history = load_prices(symbols, key, args.sleep, out / "cache")

    # Statistics and charts use the latest N_POINTS bars; the forecasts use all history.
    prices = history.tail(N_POINTS)
    rets = np.log(prices).diff().dropna()
    history_rets = np.log(history).diff().dropna()
    print(f"\n{len(prices)} prices -> {len(rets)} daily returns "
          f"({prices.index[0].date()} to {prices.index[-1].date()})")
    print(f"Forecast models train on {len(history_rets)} daily returns "
          f"({history.index[0].date()} to {history.index[-1].date()})")

    table = correlation_table(rets)
    corr = rets.corr()
    table.to_csv(out / "summary.csv")
    corr.to_csv(out / "correlation_matrix.csv")
    print("\nCorrelation with the S&P (ranked):")
    print(table.round(3).to_string())

    res, next_pred, ridge_pred, coefs, alpha = walk_forward(history_rets)
    res.to_csv(out / "predictions.csv")
    sc = score(res)
    comparison = model_comparison(res)
    comparison.to_csv(out / "model_comparison.csv")
    save_forecast_history(out, prices, next_pred, alpha, sc, args.synthetic, ridge_pred=ridge_pred)
    print(f"\nWalk-forward SPY next-day models ({sc['test_days']} out-of-sample days, best RMSE first):")
    print(comparison.drop(columns="test_days").round(4).to_string())
    verdict = "beats" if sc["rmse_model"] < sc["rmse_zero"] else "does NOT beat"
    print(f"  -> headline model {verdict} always predicting 0% on RMSE.")
    print(f"\nRidge challenger: alpha={alpha:.1f}; largest coefficients (per 1.00 of daily log return):\n"
          f"{coefs.head(5).round(4).to_string()}")
    forecast_date = next_trading_day(prices.index[-1].date())
    print(f"\nData through {prices.index[-1].date()}, forecast for SPY on {forecast_date}: "
          f"{next_pred * 100:+.3f}% ({HEADLINE_MODEL}); ridge challenger {ridge_pred * 100:+.3f}% "
          "(treat as a sanity-check output, not a trading signal)")

    chart_heatmap(corr, out / "correlation_heatmap.png")
    chart_beta(table, out / "beta_vs_spy.png")
    chart_pred(res, out / "prediction_vs_actual.png")
    print(f"\nSaved tables and charts to {out.resolve()}")


if __name__ == "__main__":
    main()