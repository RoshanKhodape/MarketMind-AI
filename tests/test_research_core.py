"""Offline smoke tests for the research feature and risk calculations."""
import sys
import types
import unittest
import numpy as np
import pandas as pd

# Keep tests offline: the core feature builder must not need a Yahoo request.
stub = types.ModuleType("data_fetcher")
stub.get_intraday_data = lambda *args, **kwargs: None
stub.normalize_symbol = lambda value: value
sys.modules.setdefault("data_fetcher", stub)

from tree_model_comparison import build_frame, FEATURES
from intraday_risk import build_risk_levels
from live_signal import _feature_row


class ResearchCoreTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2025-01-01", periods=700, freq="15min", tz="Asia/Kolkata")
        rng = np.random.default_rng(7)
        close = 22000 * np.exp(np.cumsum(rng.normal(0, 0.0008, len(index))))
        self.data = pd.DataFrame({
            "Open": close * (1 + rng.normal(0, 0.0002, len(index))),
            "High": close * 1.001,
            "Low": close * 0.999,
            "Close": close,
            "Volume": rng.integers(100, 10000, len(index)),
        }, index=index)

    def test_feature_frame_has_expected_columns_and_no_future_rows(self):
        frame = build_frame(self.data, horizon=4)
        self.assertTrue(set(FEATURES + ["target", "future_return"]).issubset(frame.columns))
        self.assertEqual(frame.index[-1], self.data.index[-5])
        self.assertTrue(frame["target"].isin([0, 1]).all())

    def test_risk_levels_are_directionally_consistent(self):
        entry = float(self.data["Close"].iloc[-1])
        buy = build_risk_levels(self.data, entry, "BUY")
        sell = build_risk_levels(self.data, entry, "SELL")
        self.assertLess(buy["stop_loss"], entry)
        self.assertGreater(buy["target"], entry)
        self.assertGreater(sell["stop_loss"], entry)
        self.assertLess(sell["target"], entry)
        self.assertGreaterEqual(buy["quantity_estimate"], 0)

    def test_live_feature_row_matches_training_feature_definitions(self):
        future = self.data.iloc[-1:].copy()
        extra = pd.concat([future] * 4)
        extra.index = pd.date_range(self.data.index[-1] + pd.Timedelta(minutes=15), periods=4, freq="15min", tz="Asia/Kolkata")
        extended = pd.concat([self.data, extra])
        expected = build_frame(extended, horizon=4).iloc[[-1]][FEATURES]
        actual = _feature_row(self.data)
        self.assertEqual(list(actual.columns), FEATURES)
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10)

    def test_no_trade_has_no_risk_levels(self):
        result = build_risk_levels(self.data, float(self.data["Close"].iloc[-1]), "NO TRADE")
        self.assertIsNone(result["stop_loss"])
        self.assertEqual(result["quantity_estimate"], 0)


if __name__ == "__main__":
    unittest.main()
