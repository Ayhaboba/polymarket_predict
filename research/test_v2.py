"""Offline v2 regression tests; run alongside the original tests."""
import unittest
import numpy as np
import pandas as pd
from run_v2 import at, build_features, execution, fit_ridge, infer, select, summarize


def panel():
    t = 86400 * 20000
    sec = np.arange(10, 300, 10)
    mid = .4 + sec / 2000.
    return pd.DataFrame(dict(start=t, time=t+sec, day=20000, sec=sec, mid=mid,
        u=mid+.005, d=1-mid+.005, us=50., ds=40., spread=.01,
        ok=True, winner=1, spot=.3, perp=.5,
        spot_mid=.1+sec/100000, perp_mid=.101+sec/100000))


class V2Tests(unittest.TestCase):
    def test_exact_lookup_gap(self):
        d = panel().drop(index=4)
        self.assertTrue(pd.isna(at(d, 10).loc[3, "mid"]))
        self.assertAlmostEqual(at(d, 20).loc[3, "mid"], d.loc[5, "mid"])

    def test_causal_features(self):
        d = panel()
        a, b, valid = build_features(d)
        self.assertTrue(valid[3])
        d.loc[4:, ["mid", "spot", "spot_mid", "perp_mid"]] = .9
        d["winner"] = -1
        c, e, _ = build_features(d)
        np.testing.assert_array_equal(a.iloc[3], c.iloc[3])
        np.testing.assert_array_equal(b.iloc[3], e.iloc[3])

    def test_execution_delays_and_missing(self):
        d = panel()
        r = execution(d)
        self.assertTrue(r[0, 1]["filled"][3])
        self.assertEqual(r[10, 1]["exit"][3], 20)
        d.loc[4, "ok"] = False
        r = execution(d)
        self.assertTrue(np.isnan(r[10, 1]["net"][3]))
        d.loc[4, "ok"] = True
        d.loc[4, "us"] = 1
        r = execution(d)
        self.assertEqual(r[10, 1]["net"][3], 0.)
        self.assertFalse(r[10, 1]["filled"][3])

    def test_ridge_training_mask(self):
        x = np.arange(100, dtype=float).reshape(-1, 1)
        y = 2*x + 1
        mask = np.arange(100) < 70
        a = fit_ridge(x, y, mask)
        y[70:] = 9999
        b = fit_ridge(x, y, mask)
        np.testing.assert_array_equal(infer(x, a), infer(x, b))

    def test_gate_requires_both_delays(self):
        d = panel()
        p = np.tile([.02, .01, -.01, .012], (len(d), 1))
        valid = d.sec.between(40, 230).to_numpy()
        calls = select(d, valid, p)
        self.assertEqual(calls.sec.tolist(), [40])
        self.assertEqual(calls.side.tolist(), [-1])
        self.assertAlmostEqual(calls.proxy5.iloc[0], .011)
        r, _ = summarize(calls, execution(d), 20000, 20001)
        self.assertAlmostEqual(r["proxy5"]["opportunity"]["mean"],
            (r["0"]["opportunity"]["mean"] + r["10"]["opportunity"]["mean"]) / 2)


if __name__ == "__main__":
    unittest.main()
