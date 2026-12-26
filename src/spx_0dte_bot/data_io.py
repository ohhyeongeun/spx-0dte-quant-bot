"""Validated CSV/JSONL loaders for historical 15m OHLCV bars and 1m option chains."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import List

from spx_0dte_bot.models import Bar15m, OptionQuote


def load_bars_15m_csv(csv_path: str | Path) -> List[Bar15m]:
    """Load and validate completed 15-minute OHLCV bars from CSV.

    Required columns: timestamp, open, high, low, close [, volume]
    Validates monotonic timestamps and OHLC consistency to prevent lookahead/corrupt bars.
    """
    path = Path(csv_path)
    bars: List[Bar15m] = []
    prev_ts: datetime | None = None

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, start=2):
            ts = datetime.fromisoformat(row["timestamp"].strip())
            if prev_ts is not None and ts <= prev_ts:
                raise ValueError(f"Line {line_no}: non-monotonic timestamp {ts} <= {prev_ts}")
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            vol = float(row.get("volume") or 0.0)
            if l <= 0 or o <= 0 or h < max(o, c) or l > min(o, c):
                raise ValueError(f"Line {line_no}: inconsistent OHLC ({o}, {h}, {l}, {c})")
            bars.append(Bar15m(timestamp=ts, open=o, high=h, low=l, close=c, volume=vol))
            prev_ts = ts

    return bars


def load_option_chain_csv(csv_path: str | Path) -> List[OptionQuote]:
    """Load and sanitize an NBBO 0DTE option chain snapshot from CSV.

    Required columns: strike, right, bid, ask, bid_size, ask_size [, iv]
    Automatically skips crossed or negative quotes.
    """
    path = Path(csv_path)
    quotes: List[OptionQuote] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            strike = float(row["strike"])
            right = row["right"].strip().upper()
            bid = float(row["bid"])
            ask = float(row["ask"])
            bid_sz = int(float(row["bid_size"]))
            ask_sz = int(float(row["ask_size"]))
            iv_raw = row.get("iv")
            iv = float(iv_raw) if iv_raw not in (None, "") else None
            if right not in ("P", "C") or strike <= 0 or bid < 0 or ask < bid:
                continue
            quotes.append(
                OptionQuote(
                    strike=strike,
                    right=right,
                    bid=bid,
                    ask=ask,
                    bid_size=max(0, bid_sz),
                    ask_size=max(0, ask_sz),
                    iv=iv,
                )
            )

    return quotes
