"""Exploratory DOGE v2: multi-horizon ARX -> regime interactions -> net PnL.

No real orders. A five-second fill is unobserved on a ten-second grid.
Run from repository root: python research/run_v2.py
"""
import argparse
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from dataset import FIRST, VALID, TEST, LAST, REVISION, dataset
from run import BASE, COST, QTY, fee, interval, epoch_day, save

HORIZONS = (10, 20, 30, 60)
DELAYS = (0, 10)
SIDES = (1, -1)
SPLIT = date(2026, 9, 15)
MIN_EDGE = .005
STRESS = .05
VARIANTS = ("full", "no_regime", "no_forecast", "no_cross")


def at(d, seconds):
    """Exact same-contract timestamp lookup; never forward-fill a gap."""
    f = d.set_index("time").reindex(d.time.to_numpy() + seconds)
    f.index = d.index
    return f.where(f.start.eq(d.start))


def book_ok(d):
    return d.ok.eq(True).to_numpy() & np.isfinite(d.mid.to_numpy())


def build_features(d):
    a, b, c = (at(d, -k) for k in (10, 20, 30))
    mid = d.mid.to_numpy()
    lag1 = mid - a.mid.to_numpy()
    lag2 = a.mid.to_numpy() - b.mid.to_numpy()
    lag3 = b.mid.to_numpy() - c.mid.to_numpy()
    poly = (d.ds - d.us) / (d.ds + d.us)
    old_poly = (a.ds - a.us) / (a.ds + a.us)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot = np.log(d.spot_mid.where(d.spot_mid > 0))
        perp = np.log(d.perp_mid.where(d.perp_mid > 0))
        first = d[d.sec.eq(10)].set_index("start").spot_mid
        anchor = np.log(d.start.map(first).where(lambda x: x > 0))
        raw = {
            "lag10": lag1, "lag20": lag2, "lag30": lag3,
            "level": 2 * mid - 1, "poly": poly,
            "poly_change": poly - old_poly,
            "poly_spread": poly * d.spread,
            "spot_imb": d.spot, "perp_imb": d.perp,
            "spot_imb_change": d.spot - a.spot,
            "perp_imb_change": d.perp - a.perp,
            "imb_divergence": d.perp - d.spot,
            "spot_return10": spot - np.log(a.spot_mid.where(a.spot_mid > 0)),
            "spot_return30": spot - np.log(c.spot_mid.where(c.spot_mid > 0)),
            "perp_return10": perp - np.log(a.perp_mid.where(a.perp_mid > 0)),
            "perp_return30": perp - np.log(c.perp_mid.where(c.perp_mid > 0)),
            "basis": perp - spot,
            # First available 10-second Binance snapshot, NOT settlement oracle.
            "spot_from_first": spot - anchor,
        }
    regime = {
        "vol": np.sqrt((lag1**2 + lag2**2 + lag3**2) / 3),
        "remaining": (300 - d.sec) / 300,
        "spread": d.spread,
        "depth": np.log1p(np.minimum(d.us, d.ds)),
        "agreement": np.sign(d.spot) * np.sign(d.perp),
    }
    raw, regime = pd.DataFrame(raw, index=d.index), pd.DataFrame(regime, index=d.index)
    valid = (book_ok(d) & book_ok(a) & book_ok(b) & book_ok(c)
             & d.sec.between(40, 230).to_numpy()
             & np.isfinite(raw).all(axis=1).to_numpy()
             & np.isfinite(regime).all(axis=1).to_numpy())
    return raw, regime, valid


def fit_ridge(x, y, mask, alpha=100.):
    """Fit scaling and intercept on the designated training period only."""
    xx = x[mask]
    if not len(xx):
        raise ValueError("Empty training fold")
    mu, sigma = xx.mean(axis=0), xx.std(axis=0)
    sigma = np.where(sigma > 1e-12, sigma, 1.)
    z = (xx - mu) / sigma
    ys = np.asarray(y)[mask]
    weights, intercepts, counts = [], [], []
    for col in ys.T:
        good = np.isfinite(col)
        if good.sum() < max(10, x.shape[1] + 1):
            raise ValueError("Insufficient labeled training rows")
        a = z[good]
        xbar, ybar = a.mean(axis=0), col[good].mean()
        centered = a - xbar
        w = np.linalg.solve(centered.T @ centered + alpha * np.eye(x.shape[1]),
                            centered.T @ (col[good] - ybar))
        weights.append(w)
        intercepts.append(ybar - xbar @ w)
        counts.append(int(good.sum()))
    return dict(mean=mu, scale=sigma, weights=np.array(weights).T,
                intercept=np.array(intercepts), counts=counts)


def infer(x, model):
    return (x - model["mean"]) / model["scale"] @ model["weights"] + model["intercept"]


def mid_targets(d):
    targets = []
    for h in HORIZONS:
        f = at(d, h)
        targets.append(np.where(book_ok(f), f.mid - d.mid, np.nan))
    return np.column_stack(targets)


def execution(d, rate=COST):
    """Per-share net, for both sides and both observed delays.

    No fill on a valid book that fails price/depth limits: zero PnL.
    Unobserved entry book: unknown PnL, not a free cancellation.
    Exit first valid bid from 20 through 60 seconds after entry, else settlement.
    """
    result = {}
    winner = d.winner.to_numpy(dtype=float)
    for delay in DELAYS:
        e = at(d, delay)
        observed = book_ok(e)
        for side in SIDES:
            up = side == 1
            ask = (e.u if up else e.d).to_numpy()
            depth = (e.us if up else e.ds).to_numpy()
            entered = (observed & (ask >= .2) & (ask <= .8)
                       & (depth >= QTY - 1e-8))
            cost = ask + fee(ask, rate)
            pnl = np.where(observed, 0., np.nan)
            pnl[entered] = np.where(np.isfinite(winner), (winner == side).astype(float) - cost, np.nan)[entered]
            result[delay, side] = dict(net=pnl, filled=entered, observed=observed,
                                       exit=np.zeros(len(d), dtype=np.int16), cost=cost)
        for sec in range(20, 61, 10):
            f = at(d, delay + sec)
            fresh = book_ok(f) & (f.spread.to_numpy() <= .02 + 1e-8)
            for side in SIDES:
                v = result[delay, side]
                bid = 1 - (f.d if side == 1 else f.u).to_numpy()
                depth = (f.ds if side == 1 else f.us).to_numpy()
                close = (v["filled"] & (v["exit"] == 0) & fresh
                         & (depth >= QTY - 1e-8) & np.isfinite(bid))
                v["net"][close] = (bid - fee(bid, rate) - v["cost"])[close]
                v["exit"][close] = sec
    return result


def labels(ex):
    return np.column_stack([ex[k, s]["net"] for k in DELAYS for s in SIDES])


def designs(raw, regime, forecast, variant):
    if variant == "no_cross":
        raw = raw[[n for n in raw if n in ("lag10", "lag20", "lag30", "level", "poly", "poly_change", "poly_spread")]]
        regime = regime.drop(columns="agreement")
    base = raw.copy()
    if variant != "no_regime":
        base = pd.concat([base, regime], axis=1)
        for name in ("poly", "lag10", "perp_imb", "spot_imb"):
            if name in raw:
                for r in ("vol", "remaining"):
                    base[name + "_x_" + r] = raw[name] * regime[r]
    if forecast is not None and variant != "no_forecast":
        for i, h in enumerate(HORIZONS):
            name = "pred" + str(h)
            base[name] = forecast[:, i]
            if variant != "no_regime":
                for r in ("vol", "remaining"):
                    base[name + "_x_" + r] = base[name] * regime[r]
    return base


def train_models(d, raw, regime, valid, targets, ex, variant):
    first = valid & (d.day.to_numpy() < epoch_day(SPLIT))
    second = valid & (d.day.to_numpy() >= epoch_day(SPLIT)) & (d.day.to_numpy() < epoch_day(VALID))
    base = designs(raw, regime, None, variant)
    x = base.to_numpy(dtype=float)
    arx = fit_ridge(x, targets, first)
    forecast = infer(x, arx)
    meta = designs(raw, regime, forecast, variant)
    z = meta.to_numpy(dtype=float)
    # First-stage weights are frozen before the second training fold.
    pnl = fit_ridge(z, labels(ex), second)
    return dict(arx=arx, arxNames=list(base.columns), pnl=pnl, pnlNames=list(meta.columns)), forecast, infer(z, pnl)


def select(d, valid, pred):
    """Choose one side using only decision-time information; at most one call per contract."""
    p0, p10 = pred[:, :2], pred[:, 2:]
    score = np.minimum(p0, p10)
    eligible = (valid & (d.spread.to_numpy() <= .01 + 1e-8))[:, None]
    ask = d[["u", "d"]].to_numpy()
    depth = d[["us", "ds"]].to_numpy()
    mask = eligible & (ask >= .2) & (ask <= .8) & (depth >= QTY - 1e-8) & np.isfinite(score)
    score = np.where(mask, score, -np.inf)
    sideidx = np.argmax(score, axis=1)
    rows = np.arange(len(d))
    best = score[rows, sideidx]
    keep = best > MIN_EDGE
    out = d.loc[keep, ["start", "time", "sec", "day"]].copy()
    out["side"] = np.where(sideidx[keep] == 0, 1, -1)
    out["pred0"] = p0[rows, sideidx][keep]
    out["pred10"] = p10[rows, sideidx][keep]
    out["proxy5"] = (out.pred0 + out.pred10) / 2
    out["score"] = best[keep]
    return out.drop_duplicates("start")


def observed_for(calls, ex, delay, key):
    idx = calls.index.to_numpy()
    return np.where(calls.side.to_numpy() == 1,
                    ex[delay, 1][key][idx], ex[delay, -1][key][idx])


def summarize(calls, ex, begin, end):
    result, net = {}, {}
    for delay in DELAYS:
        p = observed_for(calls, ex, delay, "net")
        filled = observed_for(calls, ex, delay, "filled")
        net[delay] = p
        result[str(delay)] = dict(
            opportunity=interval(p, calls.day, begin, end),
            perFill=interval(np.where(filled, p, np.nan), calls.day, begin, end),
            fills=int(filled.sum()), missing=int((~np.isfinite(p)).sum()),
            knownTotal=float(QTY * np.nansum(p)))
    proxy = (net[0] + net[10]) / 2
    result["proxy5"] = dict(
        label="50/50 zero/ten-second mixture, not a five-second execution estimate or bound",
        opportunity=interval(proxy, calls.day, begin, end),
        missing=int((~np.isfinite(proxy)).sum()),
        knownTotal=float(QTY * np.nansum(proxy)))
    paired = np.isfinite(net[0]) & np.isfinite(net[10])
    result["pairedDelayPenalty"] = interval(np.where(paired, net[10] - net[0], np.nan), calls.day, begin, end)
    return result, net


def evaluate(d, calls, forecast, targets, valid, ex, stress, regime, vol_cut, begin, end):
    period = (d.day.to_numpy() >= begin) & (d.day.to_numpy() < end)
    calls = calls[calls.day.between(begin, end - 1)].copy()
    summary, net = summarize(calls, ex, begin, end)
    stress_summary, _ = summarize(calls, stress, begin, end)
    for delay in DELAYS:
        calls["net" + str(delay)] = net[delay]
        calls["filled" + str(delay)] = observed_for(calls, ex, delay, "filled")
    calls["netProxy5"] = (net[0] + net[10]) / 2
    calls["regime"] = np.where(regime.vol.to_numpy()[calls.index] >= vol_cut, "high_vol", "low_vol")
    calls["agreement"] = regime.agreement.to_numpy()[calls.index]
    forecasts = {}
    for i, h in enumerate(HORIZONS):
        use = period & valid & np.isfinite(targets[:, i]) & np.isfinite(forecast[:, i])
        y, p = targets[use, i], forecast[use, i]
        forecasts[str(h)] = interval(y*y - (y-p)**2, d.day.to_numpy()[use], begin, end)
    by_regime = {}
    for name in ("low_vol", "high_vol"):
        sub = calls[calls.regime.eq(name)]
        by_regime[name] = summarize(sub, ex, begin, end)[0]
    return dict(signals=len(calls), forecasts=forecasts, execution=summary,
                stressFee=stress_summary, regimes=by_regime, tradable=False), calls


def jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    end = LAST + timedelta(days=1)
    d = dataset(args.data, end, args.fetch).reset_index(drop=True)
    raw, regime, valid = build_features(d)
    targets = mid_targets(d)
    print("[v2] Building execution targets at 0 and 10 seconds", flush=True)
    ex = execution(d)
    stress = execution(d, STRESS)
    vol_cut = float(regime.vol[valid & (d.day < epoch_day(SPLIT))].median())
    if not np.isfinite(vol_cut):
        raise ValueError("No valid training regime")
    out = BASE / "reports" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    reports, models = {}, {}
    for variant in VARIANTS:
        print("[v2] Fitting", variant, flush=True)
        model, forecast, pred = train_models(d, raw, regime, valid, targets, ex, variant)
        calls = select(d, valid, pred)
        models[variant] = jsonable(model)
        reports[variant] = {}
        for name, a, b in (("validation", VALID, TEST), ("seen_test", TEST, end)):
            r, selected = evaluate(d, calls, forecast, targets, valid, ex, stress,
                                    regime, vol_cut, epoch_day(a), epoch_day(b))
            reports[variant][name] = r
            selected.to_csv(out / (variant + "_" + name + ".csv"), index=False)
            print("[v2]", variant, name, "signals", r["signals"],
                  "net/share", {k: r["execution"][k]["opportunity"]["mean"] for k in ("0", "10", "proxy5")}, flush=True)
    save("model_v2.json", dict(source=REVISION, trainSplit=str(SPLIT), threshold=MIN_EDGE,
         targetLatencySeconds=5, observedDelays=list(DELAYS), horizons=list(HORIZONS),
         outputOrder=["0_up", "0_down", "10_up", "10_down"], fee=COST, stressFee=STRESS,
         volatilityCut=vol_cut, status="EXPLORATORY_WAIT", historicalFeesVerified=False,
         actualFiveSecondExecutionVerified=False, independentHoldout=False,
         models=models, reports=reports))
    print("[v2] Report: web/model_v2.json; decision: WAIT (no independent test or 5s data)", flush=True)


if __name__ == "__main__":
    main()
