"""Regression tests for the frozen DOGE experiment; no external data required."""
import json
import unittest
import numpy as np
import pandas as pd
from dataset import epoch_seconds
from run import ABLATIONS, aligned, evaluate, features, fee, interval, predict, trade


def panel():
    t = 86400 * 20000
    sec = np.array([10, 20, 30, 40, 50, 60])
    mid = np.array([.50, .51, .55, .57, .58, .59])
    return pd.DataFrame(dict(start=t, time=t+sec, sec=sec, day=20000,
        winner=1, ok=True, u=mid+.005, d=1-mid+.005, mid=mid,
        spread=.01, us=20., ds=40., spot=.8, perp=.3))


class ResearchTests(unittest.TestCase):
    def test_timestamps_units(self):
        for unit in ("ms", "us", "ns"):
            s = pd.Series(pd.to_datetime([1797638400, 1797638410], unit="s", utc=True)).dt.as_unit(unit)
            self.assertEqual(epoch_seconds(s).tolist(), [1797638400, 1797638410])

    def test_gap_and_boundary(self):
        d = panel().drop(index=2)
        self.assertTrue(pd.isna(aligned(d, 1).loc[1, "mid"]))
        d = panel()
        d.loc[2, "start"] += 300
        self.assertTrue(pd.isna(aligned(d, 1).loc[1, "mid"]))

    def test_ablation_mapping(self):
        self.assertEqual(ABLATIONS, dict(lag=[0], level=[1], poly=[2,3], spot=[4], perp=[5]))

    def test_causal_features(self):
        d = panel()
        a, valid = features(d)
        d.loc[2:, "mid"] = .9
        d["winner"] = -1
        b, _ = features(d)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertTrue(valid[1])

    def test_single_signal_and_execution(self):
        d = panel()
        w = np.array([0,0,.2,0,0,0])
        calls = predict(d, w)
        self.assertEqual(calls.sec.tolist(), [20])
        lookup = d.set_index(["start","sec"])
        for delay in (0,10):
            p, hold, entered, elapsed, paid = trade(calls, lookup, delay)
            self.assertTrue(entered[0])
            self.assertEqual(elapsed[0], 10)
            bid = d.loc[2+delay//10,"mid"]-.005
            self.assertAlmostEqual(p[0], bid-fee(bid)-paid[0]-fee(paid[0]))
            self.assertAlmostEqual(hold[0], 1-paid[0]-fee(paid[0]))
            p_high = trade(calls, lookup, delay, .07)[0]
            self.assertLess(p_high[0], p[0])

    def test_missing_exit_and_missing_winner(self):
        d = panel()
        calls = predict(d, np.array([0,0,.2,0,0,0]))
        d.loc[d.sec>20,"ok"] = False
        result = trade(calls, d.set_index(["start","sec"]), 0)
        self.assertEqual(result[3][0], 0)
        self.assertAlmostEqual(result[0][0], result[1][0])
        calls["winner"] = np.nan
        self.assertTrue(np.isnan(trade(calls, d.set_index(["start","sec"]), 0)[0][0]))

    def test_empty_signal_report(self):
        d = panel()
        report, calls = evaluate(d, np.zeros(6), {}, 20000, 20001)
        self.assertEqual(len(calls), 0)
        self.assertIsNone(report["mse"])
        self.assertFalse(report["tradable"])
        json.dumps(report, allow_nan=False)

    def test_bootstrap(self):
        a = interval(np.array([.02,.02,np.nan]), [20000,20001,20001], 20000,20003)
        self.assertEqual(a["n"], 2)
        self.assertEqual(a["days"], 2)
        self.assertAlmostEqual(a["low"], .02)


if __name__ == "__main__":
    unittest.main()
