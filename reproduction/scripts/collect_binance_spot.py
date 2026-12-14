#!/usr/bin/env python3
"""Collect Binance Spot depth5 snapshots and individual trades into daily CSV files.

Run with Python 3.10+ and websocket-client. Use --help for the available options.
"""

import argparse
import csv
import json
import logging
import math
import re
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


WS_ENDPOINT = "wss://data-stream.binance.vision"
REST_ENDPOINT = "https://data-api.binance.vision/api/v3/exchangeInfo"
DEPTH_STREAM = "depth5@100ms"
TRADE_STREAM = "trade"
DEPTH_GAP_NS = 5_000_000_000
DAY_NS = 86_400_000_000_000
DEPTH_COLUMNS = (
    "local_timestamp",
    *(f"{side}_{field}_{i}" for side in ("bid", "ask")
      for i in range(1, 6) for field in ("price", "qty")),
    "mid_price",
    "local_timestamp_us",
    "receive_monotonic_ns",
    "last_update_id",
    "connection_id",
)
TRADE_COLUMNS = (
    "timestamp_us",
    "price",
    "qty",
    "is_buyer_maker",
    "trade_id",
    "event_timestamp_us",
    "local_timestamp_us",
    "receive_monotonic_ns",
    "connection_id",
)
LOG = logging.getLogger("collector")


@dataclass
class SymbolCounts:
    depth_rows: int = 0
    trade_rows: int = 0
    last_depth_ns: int | None = None
    last_trade_id: int | None = None


class Capture:
    def __init__(self, path, streams, symbols):
        self.path = path
        self.streams = streams
        self.counts = {symbol: SymbolCounts() for symbol in symbols}
        self.files = {}
        self.day_number = None
        self.events = (path / "events.jsonl").open("x", encoding="utf-8", buffering=1)

    def event(self, name, **details):
        json.dump({"event": name, "local_timestamp_us": time.time_ns() // 1000, **details},
                  self.events, ensure_ascii=False)
        self.events.write("\n")

    def flush(self):
        for handle, _ in self.files.values():
            handle.flush()

    def close_day(self):
        for handle, _ in self.files.values():
            handle.close()
        self.files.clear()

    def close(self):
        try:
            self.close_day()
        finally:
            self.events.close()

    def write(self, symbol, kind, received_ns, row):
        day_number = received_ns // DAY_NS
        if day_number != self.day_number:
            self.close_day()
            self.day_number = day_number
        key = (symbol, kind)
        if key not in self.files:
            date = datetime.fromtimestamp(day_number * 86400, timezone.utc).date()
            path = self.path / f"{symbol.lower()}_{kind}_{date}.csv"
            handle = path.open("a", encoding="utf-8", newline="")
            writer = csv.writer(handle)
            self.files[key] = (handle, writer)
            if handle.tell() == 0:
                writer.writerow(DEPTH_COLUMNS if kind == "depth5" else TRADE_COLUMNS)
        self.files[key][1].writerow(row)

    def record(self, message, received_ns, monotonic_ns, connection_id):
        try:
            envelope = json.loads(message)
            data = envelope["data"]
            if data.get("e") == "serverShutdown":
                return False
            symbol, kind = self.streams[envelope["stream"]]
            if kind == "depth5":
                row = depth_row(data, received_ns, monotonic_ns, connection_id)
            else:
                row = trade_row(data, symbol, received_ns, monotonic_ns, connection_id)
        except (AttributeError, ArithmeticError, KeyError, TypeError, ValueError) as error:
            self.event("invalid_message", connection_id=connection_id, reason=str(error))
            return True

        count = self.counts[symbol]
        if kind == "depth5":
            if count.last_depth_ns is not None:
                gap_ns = monotonic_ns - count.last_depth_ns
                if gap_ns > DEPTH_GAP_NS:
                    self.event("depth_gap", symbol=symbol, connection_id=connection_id,
                               gap_ms=gap_ns // 1_000_000)
            count.last_depth_ns = monotonic_ns
            count.depth_rows += 1
        else:
            trade_id = data["t"]
            previous = count.last_trade_id
            if previous is not None and trade_id != previous + 1:
                self.event("trade_id_gap" if trade_id > previous else "trade_id_non_increasing",
                           symbol=symbol, connection_id=connection_id,
                           previous_id=previous, current_id=trade_id)
            if previous is None or trade_id > previous:
                count.last_trade_id = trade_id
            count.trade_rows += 1
        self.write(symbol, kind, received_ns, row)
        return True

    def totals(self):
        return {symbol: {"depth_rows": count.depth_rows, "trade_rows": count.trade_rows}
                for symbol, count in self.counts.items()}


def depth_row(data, received_ns, monotonic_ns, connection_id):
    bids, asks = data["bids"], data["asks"]
    levels = bids + asks
    if len(bids) != 5 or len(asks) != 5 or any(len(level) != 2 for level in levels):
        raise ValueError("expected five (price, quantity) levels on each side")
    bid, ask = Decimal(bids[0][0]), Decimal(asks[0][0])
    if not 0 < bid < ask:
        raise ValueError("invalid best bid or ask")
    return (
        received_ns // 1_000_000,
        *(value for level in levels for value in level),
        (bid + ask) / 2,
        received_ns // 1000,
        monotonic_ns,
        int(data["lastUpdateId"]),
        connection_id,
    )


def trade_row(data, symbol, received_ns, monotonic_ns, connection_id):
    if data["e"] != "trade" or data["s"] != symbol:
        raise ValueError("unexpected trade event or symbol")
    trade_time, event_time, trade_id = data["T"], data["E"], data["t"]
    if (type(trade_time) is not int or type(event_time) is not int
            or min(trade_time, event_time) < 1_000_000_000_000_000):
        raise ValueError("expected exchange timestamps in Unix microseconds")
    if type(data["m"]) is not bool or type(trade_id) is not int:
        raise ValueError("expected a Boolean maker flag and an integer trade ID")
    return (
        trade_time, data["p"], data["q"], data["m"], trade_id, event_time,
        received_ns // 1000, monotonic_ns, connection_id,
    )


def make_streams(symbols):
    streams = {}
    for symbol in symbols:
        streams[f"{symbol.lower()}@{DEPTH_STREAM}"] = (symbol, "depth5")
        streams[f"{symbol.lower()}@{TRADE_STREAM}"] = (symbol, "trades")
    return streams


def save_exchange_info(capture, symbols):
    query = urlencode({"symbols": json.dumps(symbols, separators=(",", ":"))})
    try:
        with urlopen(f"{REST_ENDPOINT}?{query}", timeout=5) as response:
            info = json.load(response)
    except (OSError, ValueError) as error:
        capture.event("exchange_info_unavailable", reason=str(error))
        LOG.warning("Could not save symbol filters: %s", error)
        return
    (capture.path / "exchange_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def collect(capture, websocket, url, stop, deadline):
    connection_id = 0
    backoff = 1
    flush_at = time.monotonic() + 5
    report_at = time.monotonic() + 60
    network_errors = (OSError, websocket.WebSocketException)

    while not stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        connection_id += 1
        try:
            ws = websocket.create_connection(url, timeout=min(8, remaining))
        except network_errors as error:
            reason = str(error)
        else:
            LOG.info("Connected (session %d)", connection_id)
            capture.event("connected", connection_id=connection_id)
            connected_at = last_message = time.monotonic()
            reason = "capture stopped"
            try:
                ws.settimeout(1)
                while not stop.is_set() and time.monotonic() < deadline:
                    try:
                        message = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        if time.monotonic() - last_message >= 30:
                            reason = "no stream messages for 30 seconds"
                            break
                    except network_errors as error:
                        reason = str(error)
                        break
                    else:
                        received_ns, monotonic_ns = time.time_ns(), time.monotonic_ns()
                        if not message:
                            reason = "remote socket closed"
                            break
                        last_message = time.monotonic()
                        if not capture.record(message, received_ns, monotonic_ns, connection_id):
                            reason = "serverShutdown"
                            break
                    now = time.monotonic()
                    if now >= flush_at:
                        capture.flush()
                        flush_at = now + 5
                    if now >= report_at:
                        LOG.info("Rows written: %s", capture.totals())
                        report_at = now + 60
            finally:
                ws.close(timeout=1)
                capture.flush()
            if time.monotonic() - connected_at >= 30:
                backoff = 1

        capture.event("disconnected", connection_id=connection_id, reason=reason)
        if stop.is_set() or time.monotonic() >= deadline:
            break
        delay = min(backoff, max(0, deadline - time.monotonic()))
        LOG.warning("Connection ended (%s). Reconnecting in %.1f s", reason, delay)
        stop.wait(delay)
        backoff = min(backoff * 2, 60)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["ETHUSDT"],
                        help="Binance Spot symbols (default: ETHUSDT)")
    parser.add_argument("--minutes", type=float, help="Stop after this many minutes")
    parser.add_argument("--output", type=Path,
                        default=Path("reproduction/inputs/market_data"),
                        help="Parent directory for the new recording")
    args = parser.parse_args()
    args.symbols = list(dict.fromkeys(symbol.upper() for symbol in args.symbols))
    if any(not re.fullmatch(r"[A-Z0-9]{3,24}", symbol) for symbol in args.symbols):
        parser.error("--symbols must contain Binance symbols such as ETHUSDT")
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("--minutes must be a positive finite number")
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        import websocket
        if not hasattr(websocket, "create_connection"):
            raise ImportError("websocket-client not installed")
    except ImportError:
        LOG.error("Install the WebSocket client with: python3 -m pip install websocket-client")
        return 2

    started = datetime.now(timezone.utc)
    path = args.output.expanduser().resolve() / (
        started.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    )
    path.mkdir(parents=True, exist_ok=False)
    streams = make_streams(args.symbols)
    url = f"{WS_ENDPOINT}/stream?streams={'/'.join(streams)}&timeUnit=MICROSECOND"
    metadata = {
        "started_utc": started.isoformat(),
        "venue": "Binance Spot",
        "symbols": args.symbols,
        "stream_url": url,
        "file_date": "UTC receive date",
        "depth_timestamp": "local receipt; the partial depth stream has no exchange timestamp",
        "trade_timestamp": "exchange trade time in Unix microseconds",
        "event_timestamp": "exchange event time in Unix microseconds",
        "local_timestamp": "local receipt in Unix milliseconds",
        "local_timestamp_us": "local receipt in Unix microseconds",
        "receive_monotonic_ns": "monotonic clock in nanoseconds within this recording",
    }
    (path / "session.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    LOG.info("Recording to %s", path)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    capture = Capture(path, streams, args.symbols)
    try:
        save_exchange_info(capture, args.symbols)
        deadline = math.inf if args.minutes is None else time.monotonic() + args.minutes * 60
        collect(capture, websocket, url, stop, deadline)
        totals = capture.totals()
        capture.event("finished", rows=totals, interrupted=stop.is_set())
    finally:
        capture.close()
    LOG.info("Finished: %s", totals)
    absent = [symbol for symbol, rows in totals.items() if not all(rows.values())]
    if absent:
        LOG.warning("Both streams were not received for: %s", ", ".join(absent))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
