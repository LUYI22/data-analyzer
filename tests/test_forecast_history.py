import csv
import datetime as dt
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
                (None, None, None),
                (100.0, 101.0, 1.0),
                (None, None, None),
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


if __name__ == "__main__":
    unittest.main()
