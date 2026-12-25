"""Rebuild fixed 10-second observations from the original, versioned CC BY 4.0 files."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from http.client import HTTPException
from urllib.error import HTTPError
from time import sleep
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REVISION = "a5b32a8414492e3456bf4d9b3c796b5ef42c2406"
ROOT = f"https://huggingface.co/datasets/RabbitGo777/polymarket-updown-10s/resolve/{REVISION}"
FIRST, VALID, TEST, LAST = [date.fromisoformat("2026-" + m) for m in ("08-16", "10-15", "11-15", "12-24")]
MARKET = "polymarket.doge.5m"
EXCHANGE = "binance.doge"


def days(first, end):
    return [first + timedelta(days=i) for i in range((end - first).days)]


def path(directory, kind, day):
    return directory / f"{kind}_{day:%Y%m%d}.v4.10s.parquet"


def download(job):
    directory, kind, day = job
    target = path(directory, kind, day)
    if target.exists():
        try:
            pq.read_metadata(target)
            return
        except (OSError, ValueError):
            print(f"[download] Invalid cache: {target.name}; fetching again", flush=True)
    url = f"{ROOT}/data/{day}/{target.name}"
    temp = target.with_suffix(".part")
    attempts = 8
    for attempt in range(1, attempts + 1):
        try:
            request = Request(url, headers={"User-Agent": "polymarket_predict/1.0"})
            with urlopen(request, timeout=120) as response:
                raw = response.read()
                expected = response.headers.get("Content-Length")
                if expected is not None and len(raw) != int(expected):
                    raise ValueError(f"Incomplete response: {len(raw)} of {expected} bytes")
            if raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
                raise ValueError(f"Bad parquet at {url}")
            temp.write_bytes(raw)
            pq.read_metadata(temp)
            temp.replace(target)
            print(f"[download] OK {target.name} ({len(raw):,} bytes)", flush=True)
            return
        except (OSError, ValueError, HTTPException) as exc:
            temp.unlink(missing_ok=True)
            if isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise RuntimeError(f"Cannot access {url}: HTTP {exc.code}") from exc
            print(f"[download] {target.name}: attempt {attempt}/{attempts}: {exc}", flush=True)
            if attempt == attempts:
                raise RuntimeError(f"Download failed after {attempts} attempts: {url}") from exc
            sleep(min(60, 2 ** attempt))


def epoch_seconds(series):
    """Convert timestamps independently of parquet's ms/us/ns resolution."""
    if series.isna().any():
        raise ValueError("Missing timestamp")
    seconds = series.dt.as_unit("s")
    if not series.eq(seconds).all():
        raise ValueError("Expected whole-second bar timestamps")
    return seconds.astype("int64")


def read_day(directory, day):
    market = pq.read_table(path(directory, MARKET, day), columns=(
        "ts market_start_ts market_end_ts outcome ask_price ask_price_00 ask_size_00 "
        "bid_price bid_price_00 bid_size_00 winning_outcome quote_age_ms book_age_ms book_valid"
    ).split()).to_pandas()
    market["start"] = epoch_seconds(market.market_start_ts)
    # ts starts the bar. Its last quote only becomes available ten seconds later.
    market["time"] = epoch_seconds(market.ts) + 10
    market["sec"] = market.time - market.start
    market = market[market.sec.between(10, 290) & (market.sec % 10 == 0)].copy()
    if not ((market.market_end_ts - market.market_start_ts).dt.total_seconds() == 300).all():
        raise ValueError("Unexpected contract length")
    market["valid"] = (
        market.book_valid & market.quote_age_ms.between(0, 3000) & market.book_age_ms.between(0, 3000)
        & (market.bid_price == market.bid_price_00) & (market.ask_price == market.ask_price_00)
        & (market.bid_price > 0) & (market.bid_price < market.ask_price) & (market.ask_price < 1)
        & (market.ask_size_00 > 0) & (market.bid_size_00 > 0)
    )
    up, down = [market[market.outcome == side].set_index("time", verify_integrity=True)
                for side in ("Up", "Down")]
    out = up[["start", "sec"]].copy()
    out["winner"] = up.winning_outcome.map({"Up": 1, "Down": -1})
    if (market.groupby("start").winning_outcome.nunique() > 1).any():
        raise ValueError("Conflicting outcomes")
    for leg, name in ((up, "u"), (down, "d")):
        out[name] = leg.ask_price
        # Depth reported in USDC. Restore shares (CLOB sizes are already in shares).
        out[name + "s"] = leg.ask_size_00 / leg.ask_price_00
        out[name + "b"] = leg.bid_size_00 / leg.bid_price_00
    out["ok"] = (up.valid.fillna(False) & down.valid.reindex(up.index).fillna(False)
                 & ((up.ask_price + down.bid_price - 1).abs() < 1e-8)
                 & ((up.bid_price + down.ask_price - 1).abs() < 1e-8))
    # Two independent views of the same top level. Use the smaller size.
    out["us"] = np.minimum(out.us, out.db)
    out["ds"] = np.minimum(out.ds, out.ub)
    out["mid"] = (1 + out.u - out.d) / 2
    out["spread"] = out.u + out.d - 1
    book = pq.read_table(path(directory, EXCHANGE, day), columns=(
        "ts instrument_class bid_size ask_size bid_price ask_price quote_age_ms"
    ).split()).to_pandas()
    book["time"] = epoch_seconds(book.ts) + 10
    for name in ("spot", "perp"):
        row = book[book.instrument_class == name].set_index("time", verify_integrity=True)
        valid = (row.quote_age_ms.between(0, 3000) & (row.bid_price > 0)
                 & (row.ask_price > row.bid_price) & (row.ask_size > 0) & (row.bid_size > 0))
        out[name] = ((row.bid_size - row.ask_size) / (row.bid_size + row.ask_size)).where(valid)
        out[name + "_mid"] = ((row.bid_price + row.ask_price) / 2).where(valid)
    out = out.reset_index().sort_values("time")
    return out[~out.start.isin([1797638400, 1797638700])]


def dataset(directory: Path, end, fetch):
    directory.mkdir(exist_ok=True, parents=True)
    dates = days(FIRST, end)
    if fetch:
        jobs = [(directory, kind, day) for day in dates for kind in (MARKET, EXCHANGE)]
        print(f"[download] Checking {len(jobs)} daily files (cached files are reused)", flush=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(download, jobs))
    print(f"[dataset] Reading {len(dates)} days", flush=True)
    df = pd.concat([read_day(directory, day) for day in dates], ignore_index=True)
    df["day"] = df.start // 86400
    if not df.time.is_monotonic_increasing or df.time.duplicated().any():
        raise ValueError("Unexpected date ordering")
    return df
