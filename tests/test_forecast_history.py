import csv
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import market_analysis


class SaveForecastHistoryTests(unittest.TestCase):
    def test_scores_legacy_pending_value_in_string_column(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            pd.DataFrame(
                [
                    {
                        "run_date": "2025-01-02",
                        "run_mode": "real",
                        "next_day_forecast_pct": 1.0,
                        "forecast_for_date": "2025-01-03",
                        "actual_return_pct": None,
                        "actual_direction": "pending",
                        "direction_correct": "pending",
                    }
                ]
            ).to_csv(out / "forecast_history.csv", index=False)

            original_read_csv = pd.read_csv

            def read_history_as_strings(*args, **kwargs):
                history = original_read_csv(*args, **kwargs)
                history["direction_correct"] = history[
                    "direction_correct"
                ].astype(pd.StringDtype())
                return history

            prices = pd.DataFrame(
                {"SPY": [100.0]}, index=pd.to_datetime(["2026-01-02"])
            )
            metrics = {
                "test_days": 1,
                "rmse_model": 0.1,
                "rmse_baseline": 0.2,
                "directional_accuracy": 0.5,
                "binom_p_vs_coinflip": 1.0,
                "corr_pred_vs_actual": 0.0,
            }
            actuals = [
                (None, None, None, None),
                (dt.date(2025, 1, 3), 100.0, 101.0, 1.0),
                (None, None, None, None),
            ]

            with (
                patch("market_analysis.pd.read_csv", side_effect=read_history_as_strings),
                patch("market_analysis.find_spy_actual", side_effect=actuals),
            ):
                market_analysis.save_forecast_history(
                    out, prices, 0.01, 1.0, metrics, synthetic=False
                )

            with (out / "forecast_history.csv").open(newline="") as history_file:
                rows = list(csv.DictReader(history_file))

            scored = next(row for row in rows if row["run_date"] == "2025-01-02")
            pending = next(
                row for row in rows if row["run_date"] == dt.date.today().isoformat()
            )
            self.assertEqual(scored["direction_correct"], "True")
            self.assertEqual(float(scored["actual_return_pct"]), 1.0)
            self.assertEqual(pending["direction_correct"], "")
            self.assertEqual(pending["actual_direction"], "pending")


def write_spy_cache(cache_dir: Path, closes: dict[str, float]) -> None:
    folder = cache_dir / "2025-01-01"
    folder.mkdir(parents=True)
    series = {day: {"4. close": str(close)} for day, close in closes.items()}
    (folder / "SPY.json").write_text(json.dumps({"Time Series (Daily)": series}))


class FindSpyActualTests(unittest.TestCase):
    def test_skips_holiday_after_base_date(self):
        # 2025-12-25 is Christmas: the next session after 12-24 is 12-26.
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            write_spy_cache(cache, {"2025-12-24": 100.0, "2025-12-26": 102.0})
            target, prior, close, pct = market_analysis.find_spy_actual(
                cache, dt.date(2025, 12, 24)
            )
            self.assertEqual(target, dt.date(2025, 12, 26))
            self.assertEqual((prior, close), (100.0, 102.0))
            self.assertAlmostEqual(pct, 2.0)

    def test_uses_last_close_before_holiday_as_prior(self):
        # Legacy rows score from the day before the target; 2025-11-27 was Thanksgiving.
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            write_spy_cache(
                cache, {"2025-11-26": 100.0, "2025-11-28": 99.0, "2025-12-01": 98.0}
            )
            target, prior, close, _ = market_analysis.find_spy_actual(
                cache, dt.date(2025, 11, 27)
            )
            self.assertEqual(target, dt.date(2025, 11, 28))
            self.assertEqual((prior, close), (100.0, 99.0))

    def test_pending_until_next_session_is_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            write_spy_cache(cache, {"2025-12-24": 100.0})
            self.assertEqual(
                market_analysis.find_spy_actual(cache, dt.date(2025, 12, 24)),
                (None, None, None, None),
            )


class HolidayRowTests(unittest.TestCase):
    def test_row_forecast_on_a_holiday_is_scored_and_redated(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            pd.DataFrame(
                [{
                    "run_date": "2025-12-24", "run_mode": "real",
                    "data_through_date": "2025-12-24",
                    "forecast_for_date": "2025-12-25",
                    "next_day_forecast_pct": -0.1,
                    "actual_direction": "pending", "direction_correct": None,
                }]
            ).to_csv(out / "forecast_history.csv", index=False)
            write_spy_cache(out / "cache", {"2025-12-24": 100.0, "2025-12-26": 99.0})
            prices = pd.DataFrame({"SPY": [99.0]}, index=pd.to_datetime(["2025-12-26"]))
            metrics = dict.fromkeys(
                ["test_days", "rmse_model", "rmse_baseline", "directional_accuracy",
                 "binom_p_vs_coinflip", "corr_pred_vs_actual"], 0.5)
            market_analysis.save_forecast_history(out, prices, 0.001, 1.0, metrics, synthetic=False)

            history = pd.read_csv(out / "forecast_history.csv")
            row = history[history["run_date"] == "2025-12-24"].iloc[0]
            self.assertEqual(row["forecast_for_date"], "2025-12-26")
            self.assertEqual(row["actual_direction"], "fall")
            self.assertTrue(row["direction_correct"])


class ForecastModelTests(unittest.TestCase):
    def test_drift_shrunk_mean_pulls_toward_drift(self):
        drift = market_analysis.DRIFT
        self.assertAlmostEqual(market_analysis.drift_shrunk_mean([]), drift)
        weak = market_analysis.drift_shrunk_mean([-0.01] * 50)
        self.assertGreater(weak, -0.01)
        self.assertLess(weak, drift)
        # With equal weight, the result sits halfway between the data and the drift.
        n = market_analysis.DRIFT_WEIGHT
        self.assertAlmostEqual(
            market_analysis.drift_shrunk_mean([0.002] * n), (0.002 + drift) / 2
        )

    def test_model_comparison_scores_every_model(self):
        res = pd.DataFrame(
            {
                "predicted": [0.001, 0.001, 0.001, 0.001],
                "ridge": [0.002, -0.002, 0.002, -0.002],
                "baseline": [-0.001, -0.001, -0.001, -0.001],
                "zero": [0.0, 0.0, 0.0, 0.0],
                "actual": [0.01, -0.01, 0.01, 0.01],
            }
        )
        table = market_analysis.model_comparison(res)
        self.assertEqual(len(table), 4)
        self.assertAlmostEqual(table.loc["ridge (challenger)", "directional_accuracy"], 0.75)
        self.assertAlmostEqual(table.loc["drift_shrunk_mean (headline)", "directional_accuracy"], 0.75)
        # A zero forecast makes no direction call.
        self.assertTrue(pd.isna(table.loc["zero (random walk)", "directional_accuracy"]))
        self.assertAlmostEqual(table.loc["zero (random walk)", "rmse_pct"], 1.0)
        self.assertEqual(list(table["rmse_pct"]), sorted(table["rmse_pct"]))


class CachedHistoryTests(unittest.TestCase):
    def test_merges_collection_days_and_newer_download_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            for day, closes in {
                "2025-01-02": {"2024-12-31": 1.0, "2025-01-02": 2.0},
                "2025-01-03": {"2025-01-02": 2.5, "2025-01-03": 3.0},
            }.items():
                (cache / day).mkdir()
                series = {d: {"4. close": str(c)} for d, c in closes.items()}
                (cache / day / "SPY.json").write_text(
                    json.dumps({"Time Series (Daily)": series})
                )
            closes = market_analysis.load_cached_closes(cache, "SPY")
            self.assertEqual(closes.tolist(), [1.0, 2.5, 3.0])
            self.assertEqual(closes.index[0], pd.Timestamp("2024-12-31"))


class ChallengerHistoryTests(unittest.TestCase):
    def test_legacy_rows_become_ridge_and_challenger_is_scored(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            pd.DataFrame(
                [{
                    "run_date": "2025-12-23", "run_mode": "real",
                    "data_through_date": "2025-12-23",
                    "forecast_for_date": "2025-12-24",
                    "next_day_forecast_pct": -0.05,
                    "actual_direction": "pending", "direction_correct": None,
                }]
            ).to_csv(out / "forecast_history.csv", index=False)
            write_spy_cache(
                out / "cache",
                {"2025-12-23": 100.0, "2025-12-24": 101.0, "2025-12-26": 100.0},
            )
            prices = pd.DataFrame({"SPY": [101.0]}, index=pd.to_datetime(["2025-12-24"]))
            metrics = dict.fromkeys(
                ["test_days", "rmse_model", "rmse_baseline", "rmse_ridge", "rmse_zero",
                 "directional_accuracy", "binom_p_vs_coinflip", "corr_pred_vs_actual"], 0.5)
            market_analysis.save_forecast_history(
                out, prices, 0.0003, 1.0, metrics, synthetic=False, ridge_pred=-0.001
            )

            history = pd.read_csv(out / "forecast_history.csv").set_index("run_date")
            legacy = history.loc["2025-12-23"]
            self.assertEqual(legacy["forecast_model"], "ridge")
            self.assertAlmostEqual(legacy["ridge_forecast_pct"], -0.05)
            self.assertFalse(legacy["direction_correct"])
            self.assertFalse(legacy["ridge_direction_correct"])

            today = history.loc[dt.date.today().isoformat()]
            self.assertEqual(today["forecast_model"], "drift_shrunk_mean")
            self.assertAlmostEqual(today["next_day_forecast_pct"], 0.03)
            self.assertAlmostEqual(today["ridge_forecast_pct"], -0.1)
            # Data through 12-24; the next session (12-26) fell 0.99%.
            self.assertEqual(today["forecast_for_date"], "2025-12-26")
            self.assertFalse(today["direction_correct"])
            self.assertTrue(today["ridge_direction_correct"])


if __name__ == "__main__":
    unittest.main()
