"""One fixed model, one untouched time split. Run from the repository root."""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import FIRST, LAST, TEST, VALID, REVISION, dataset

COST = 0.01
QTY = 5
NAMES = ["lag", "level", "poly", "spot", "perp"]
GROUPS = [[0], [1], [2, 3], [4], [5]]
ABLATIONS = dict(zip(NAMES, GROUPS, strict=True))
RULES = dict(rate=COST, shares=QTY, minPrice=.20, maxPrice=.80, maxSpread=.01,
             exitSpread=.02, threshold=.01, first=20, last=230, step=10, horizon=60)
BASE = Path(__file__).resolve().parents[1]
WEB = BASE / "web"
OUT = BASE / "reports"


def fee(p, rate=COST):
    return rate * p * (1 - p)


def epoch_day(day):
    return (day - FIRST).days + (FIRST - FIRST.replace(year=1970, month=1, day=1)).days


def aligned(d, k):
    """Align a lag or a target. Never shift across a gap or a market boundary."""
    obs = d.shift(-k)
    return obs.where((obs.start == d.start) & (obs.time == d.time + 10 * k))


def features(d):
    prev = aligned(d[["start", "time", "ok", "mid"]], -1)
    imbalance = (d.ds - d.us) / (d.ds + d.us)
    x = np.column_stack([d.mid - prev.mid, 2 * d.mid - 1, imbalance,
                         imbalance * (d.spread * 30).clip(upper=2), d.spot, d.perp])
    valid = (d.ok & prev.ok.eq(True) & d.sec.between(20, 230) & (d.spread < .15)
             & np.isfinite(x).all(axis=1)).to_numpy(bool)
    return x, valid


def fit(x, y, keep):
    a = x[:, keep]
    w = np.zeros(x.shape[1])
    w[keep] = np.linalg.solve(a.T @ a + 10 * np.eye(len(keep)), a.T @ y)
    return w


def predict(d, w):
    x, valid = features(d)
    change = np.where(valid, x @ w, np.nan)
    side = np.sign(change)
    price, size = np.where(side > 0, d.u, d.d), np.where(side > 0, d.us, d.ds)
    excess = abs(change) - d.spread / 2 - fee(price)
    ok = (valid & (d.spread <= RULES["maxSpread"] + 1e-8) & (size >= QTY - 1e-8)
          & (price >= .2) & (price <= .8) & (excess > RULES["threshold"]))
    calls = d[ok].copy()
    calls["delta"], calls["side"] = change[ok], side[ok]
    calls["price"], calls["edge"] = price[ok], excess[ok]
    return calls.drop_duplicates("start")


def trade(calls, lookup, delay, rate=COST):
    """Execute independently of the next price target. Use actual opposing quotes."""
    up = calls.side.to_numpy() > 0

    def book(extra):
        keys = pd.MultiIndex.from_arrays([calls.start, calls.sec + delay + extra])
        f = lookup.reindex(keys)
        return f, f.ok.eq(True).to_numpy()

    e, ok = book(0)
    ask = np.where(up, e.u, e.d)
    qty = np.where(up, e.us, e.ds)
    entered = ok & (qty >= QTY - 1e-8) & (ask >= .2) & (ask <= .8)
    cost = ask + fee(ask, rate)
    payout = (calls.side == calls.winner).astype(float).where(calls.winner.notna()).to_numpy()
    holds = np.where(entered, payout - cost, np.nan)
    profit = holds.copy()
    exit_after = np.zeros(len(calls), dtype=int)
    for sec in range(10, 61, 10):
        f, fresh = book(sec)
        bid = 1 - np.where(up, f.d, f.u)
        size = np.where(up, f.ds, f.us)
        close = (entered & (exit_after == 0) & fresh & (size >= QTY - 1e-8)
                 & (f.spread.to_numpy() <= .02 + 1e-8))
        profit[close] = bid[close] - fee(bid[close], rate) - cost[close]
        exit_after[close] = sec
    return profit, holds, entered, exit_after, ask


def interval(x, day, begin, end):
    """Ratio of total to count in resampled 3-day circular blocks, including empty days."""
    x = np.asarray(x, dtype=float)
    day = np.asarray(day, dtype=int)
    if len(x) != len(day) or end <= begin or ((day < begin) | (day >= end)).any():
        raise ValueError("Invalid bootstrap interval inputs")
    good = np.isfinite(x)
    n = end - begin
    if not good.any():
        return dict(n=0, mean=None, low=None, high=None, days=0)
    idx = np.asarray(day)[good] - begin
    sums = np.bincount(idx, np.asarray(x)[good], minlength=n)
    counts = np.bincount(idx, minlength=n)
    rng = np.random.default_rng(20261226)
    starts = rng.integers(n, size=(10000, (n + 2) // 3))
    blocks = ((starts[:, :, None] + np.arange(3)) % n).reshape(10000, -1)[:, :n]
    total = counts[blocks].sum(axis=1)
    means = sums[blocks].sum(axis=1) / np.maximum(total, 1)
    lo, hi = np.quantile(means[total > 0], [.025, .975])
    return dict(n=int(good.sum()), mean=float(sums.sum() / counts.sum()), low=float(lo),
                high=float(hi), days=int((counts > 0).sum()))


def evaluate(d, w, variants, begin, end):
    region = d[(d.day >= begin) & (d.day < end)].copy()
    calls = predict(region, w)
    lookup = region.set_index(["start", "sec"])
    nxt = lookup.reindex(pd.MultiIndex.from_arrays([calls.start, calls.sec + 10]))
    actual = np.where(nxt.ok.eq(True), nxt.mid.to_numpy() - calls.mid, np.nan)
    signed = np.asarray(actual * calls.side)
    known = np.isfinite(signed)
    hit = np.where(known, (signed > 1e-8).astype(float), np.nan)
    errors = (actual - calls.delta.to_numpy()) ** 2

    def ci(a):
        return interval(np.asarray(a), calls.day, begin, end)

    report = dict(markets=int(region.start.nunique()), slots=288 * (end - begin),
                  rows=len(region), eligibleRows=int(features(region)[1].sum()),
                  missingTargets=int((~known).sum()),
                  signals=len(calls), up=int((calls.side > 0).sum()), forecast=ci(signed),
                  correct=ci(hit), flat=int((abs(signed) < 1e-8).sum()), hitCount=int(np.nansum(hit)),
                  gain=ci(np.asarray(actual ** 2 - errors)), mse=float(np.mean(errors[known])) if known.any() else None,
                  naiveMse=float(np.mean(np.asarray(actual)[known] ** 2)) if known.any() else None, ablation={},
                  settledCorrect=ci((calls.side == calls.winner).astype(float).where(calls.winner.notna())))
    # Same rows for all refitted alternatives, no cherry-picking the subset of winning signals.
    matrix, valid = features(region)
    x = matrix[region.index.isin(calls.index)]
    for name, alt in variants.items():
        report["ablation"][name] = ci((actual - x @ alt) ** 2 - errors)
    calls["move"] = signed
    for lag, key in [(0, "instant"), (10, "delayed")]:
        p, hold, entered, elapsed, paid = trade(calls, lookup, lag)
        calls[key], calls[key + "_seconds"] = p, elapsed
        calls[key + "_ask"] = np.where(entered, paid, np.nan)
        report[key] = dict(net=ci(p), hold=ci(hold), total=float(QTY * np.nansum(p)),
                           entries=int(entered.sum()), missing=int((entered & ~np.isfinite(p)).sum()),
                           wins=int((p > 0).sum()), settlement=int((entered & (elapsed == 0)).sum()),
                           stressOneCent=ci(p - .01))
    # Sensitivity only: the original signal cohort stays fixed at COST.
    report["feeSensitivity"] = {str(rate): {key: ci(trade(calls, lookup, delay, rate)[0])
        for delay, key in [(0, "instant"), (10, "delayed")]}
        for rate in (.01, .05, .07)}
    report["predictive"] = bool(report["gain"]["n"] >= 200 and report["gain"]["low"] > 0)
    report["scenarioPass"] = report["predictive"] and all(
        report[k]["net"]["n"] >= 200 and report[k]["net"]["days"] >= 20
        and not report[k]["missing"] and report[k]["net"]["low"] > 0
        for k in ("instant", "delayed"))
    # Snapshot execution and historical market-specific fee parameters are unverified.
    report["historicalFeesVerified"] = False
    report["tradable"] = False
    return report, calls


def replay(calls, panel, w):
    # A small deterministic sample from validation. Include all surrounding steps and WAITs.
    examples = []
    for _, sig in calls[calls.sec.between(80, 200)].iloc[::-1].iterrows():
        if pd.isna(sig.winner):
            continue
        rows = panel[(panel.start == sig.start) & panel.ok].copy()
        if len(rows) < 24 or rows.spot.isna().any() or rows.perp.isna().any():
            continue
        if len(rows) < int(sig.sec // 10) + 1 or not ((rows.sec.to_numpy()[:int(sig.sec // 10) + 1] == np.arange(10, sig.sec + 11, 10)).all()):
            continue
        examples.append(dict(start=int(sig.start), signal=int(sig.sec), winner=int(sig.winner),
                             delta=float(sig.delta), rows=rows[["sec", "u", "d", "us", "ds", "spot", "perp"]].round(9).values.tolist()))
        if len(examples) == 12:
            break
    return examples


def save(name, value):
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / name).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--fetch", action="store_true", help="Download missing daily files")
    parser.add_argument("--validation-only", action="store_true")
    options = parser.parse_args()
    end = TEST if options.validation_only else LAST + timedelta(days=1)
    panel = dataset(options.data, end, options.fetch)
    train = panel[panel.day < epoch_day(VALID)]
    x, ok = features(train)
    target = aligned(train[["start", "time", "mid", "ok"]], 1)
    use = ok & target.ok.eq(True).to_numpy()
    y = (target.mid - train.mid).to_numpy()[use]
    x = x[use]
    if len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("No valid training targets or non-finite target")
    w = fit(x, y, list(range(6)))
    variants = {name: fit(x, y, [i for i in range(6) if i not in group])
                for name, group in ABLATIONS.items()}
    variants["ar"] = fit(x, y, [0, 1])
    val, v = evaluate(panel, w, variants, epoch_day(VALID), epoch_day(TEST))
    print("train", len(y), "weights", w)
    print("validation", val)
    if options.validation_only:
        return
    test, t = evaluate(panel, w, variants, epoch_day(TEST), epoch_day(end))
    print("test", test)
    save("model.json", dict(weights=w.tolist(), rules=RULES, source=REVISION, trainRows=len(y),
                            validation=val, test=test))
    save("replay.json", replay(v, panel, w))
    cols = ["start", "sec", "side", "price", "delta", "move", "winner", "instant", "instant_seconds",
            "delayed_ask", "delayed", "delayed_seconds"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("validation", v), ("test", t)):
        rows[cols].to_csv(OUT / (name + ".csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
