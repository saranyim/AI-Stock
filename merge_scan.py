#!/usr/bin/env python3
"""AI-Driven S&P 500 Scanner & Decision Pipeline (Target: >= +5% in 4 Weeks)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import warnings
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")
try:
    yf.set_tz_cache_location("/tmp/yf_cache")
except Exception:
    pass

# ==============================================================================
# PATHS & CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = next(
    (path for path in (SCRIPT_DIR / "config.json", PROJECT_ROOT / "config.json") if path.exists()),
    SCRIPT_DIR / "config.json",
)
SP500_PATH = next(
    (
        path
        for path in (
            SCRIPT_DIR / "sp500_companies.csv",
            PROJECT_ROOT / "sp500_companies.csv",
        )
        if path.exists()
    ),
    SCRIPT_DIR / "sp500_companies.csv",
)

# Today's Result & External Prompt in the SAME root folder as this script
TODAY_JSON_PATH = SCRIPT_DIR / "today_scan_results.json"
TODAY_MD_PATH = SCRIPT_DIR / "today_scan_report.md"
TODAY_PROMPT_PATH = SCRIPT_DIR / "ai_decision_prompt.txt"

# Historical & Daily Cache directories
DATA_ROOT = SCRIPT_DIR / "data"
DAILY_ROOT = DATA_ROOT / "daily"
HISTORY_PATH = DATA_ROOT / "history" / "scan_history.jsonl"

DEFAULT_AI_CONFIG = {
    "base_url": "http://localhost:8000/v1",
    "api_key": "",
    "model": "qwen35-think",
}
DEFAULT_WATCHLIST = ["BAX", "HCA", "IQV", "NXPI", "PYPL", "QCOM", "CNC", "TEL", "CDNS"]
BENCHMARKS = ["SPY", "QQQ"]

RISK_CAPITAL = 500.0
MIN_DOLLAR_VOL_M = 10.0
TARGET_RETURN_PCT = 5.0
DELAY_BETWEEN_NEWS_REQUESTS = 0.3

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
]

VERIFIED_MACRO_SOURCES = {
    "Yahoo Finance": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY,QQQ&region=US&lang=en-US",
    "Fed Policy": "https://www.federalreserve.gov/feeds/press_all.xml",
    "Seeking Alpha": "https://seekingalpha.com/feed.xml",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "OilPrice": "https://oilprice.com/rss/main",
    "Zacks": "https://www.zacks.com/rss/news/",
}


# ==============================================================================
# UTILITIES & DATA LOADING
# ==============================================================================
def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    temporary.replace(path)


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def load_config() -> dict[str, Any]:
    config = load_json(CONFIG_PATH, {})
    ai_config = {**DEFAULT_AI_CONFIG, **config.get("ai", {})}
    return {**config, "ai": ai_config}


def load_universe() -> pd.DataFrame:
    if not SP500_PATH.exists():
        raise FileNotFoundError(f"S&P 500 input not found: {SP500_PATH}")
    universe = pd.read_csv(SP500_PATH)
    symbol_column = "Symbol" if "Symbol" in universe.columns else "Ticker"
    sector_column = "GICS Sector" if "GICS Sector" in universe.columns else "Sector"
    subindustry_column = (
        "GICS Sub-Industry"
        if "GICS Sub-Industry" in universe.columns
        else "Sub-Industry"
    )
    universe["Ticker"] = (
        universe[symbol_column]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(".", "-", regex=False)
    )
    universe["Sector"] = universe.get(sector_column, "Unknown").fillna("Unknown")
    universe["SubIndustry"] = universe.get(subindustry_column, "General").fillna("General")
    return universe[["Ticker", "Sector", "SubIndustry"]].drop_duplicates("Ticker")


def expected_market_date(now: datetime | None = None) -> date:
    local_now = now or datetime.now(ZoneInfo("America/New_York"))
    candidate = local_now.date() - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def normalize_download(raw: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        for symbol in symbols:
            if symbol not in raw.columns.get_level_values(0):
                continue
            frame = raw[symbol].dropna(how="all").copy()
            frame.columns = [str(column) for column in frame.columns]
            frame["Symbol"] = symbol
            frames.append(frame.reset_index(names="Date"))
    else:
        symbol = symbols[0]
        frame = raw.dropna(how="all").copy()
        frame.columns = [str(column) for column in frame.columns]
        frame["Symbol"] = symbol
        frames.append(frame.reset_index(names="Date"))

    if not frames:
        raise RuntimeError("Yahoo Finance returned no usable price rows.")
    prices = pd.concat(frames, ignore_index=True)
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.tz_localize(None).dt.date.astype(str)
    required = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    return prices[required].sort_values(["Symbol", "Date"]).reset_index(drop=True)


def download_prices(symbols: list[str], period: str = "1y", batch_size: int = 50) -> pd.DataFrame:
    all_symbols = list(dict.fromkeys(symbols + BENCHMARKS))
    frames: list[pd.DataFrame] = []
    total_batches = math.ceil(len(all_symbols) / batch_size)
    for index in range(0, len(all_symbols), batch_size):
        batch = all_symbols[index : index + batch_size]
        batch_number = index // batch_size + 1
        print(f"[PRICE] batch {batch_number}/{total_batches}: {len(batch)} symbols", flush=True)
        for attempt in range(2):
            try:
                raw = yf.download(
                    batch,
                    period=period,
                    interval="1d",
                    auto_adjust=True,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
                if not raw.empty:
                    frames.append(normalize_download(raw, batch))
                    break
            except Exception as err:
                if attempt == 1:
                    raise RuntimeError(f"Yahoo Finance batch {batch_number} failed: {err}") from err
                time.sleep(1.5)
        time.sleep(0.4)
    return pd.concat(frames, ignore_index=True)


def create_or_load_snapshot(universe: pd.DataFrame, refresh: bool) -> tuple[Path, pd.DataFrame]:
    target_date = expected_market_date()
    target_path = DAILY_ROOT / target_date.isoformat()
    prices_path = target_path / "market_prices.csv"
    metadata_path = target_path / "metadata.json"
    metadata = load_json(metadata_path, {})

    if prices_path.exists() and metadata.get("complete") and not refresh:
        prices = pd.read_csv(prices_path)
        print(f"[CACHE] using daily snapshot {target_date}: {prices_path}")
        return target_path, prices

    if refresh or not prices_path.exists():
        print(f"[DOWNLOAD] creating snapshot for expected US session {target_date}")
        prices = download_prices(universe["Ticker"].tolist())
    else:
        prices = pd.read_csv(prices_path)

    actual_date = max(pd.to_datetime(prices["Date"]).dt.date)
    if actual_date != target_date:
        print(
            f"[DATE] latest downloaded US session is {actual_date}, "
            f"expected {target_date} (market holiday or incomplete session possible)."
        )
        target_date = actual_date
        target_path = DAILY_ROOT / target_date.isoformat()
        prices_path = target_path / "market_prices.csv"
        metadata_path = target_path / "metadata.json"

    target_path.mkdir(parents=True, exist_ok=True)
    prices.to_csv(prices_path, index=False)
    symbol_count = int(prices["Symbol"].nunique())
    metadata = {
        "schema_version": 1,
        "market_date": target_date.isoformat(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "source": "yfinance",
        "symbol_count": symbol_count,
        "complete": symbol_count > 0 and not prices.empty,
    }
    write_json(metadata_path, metadata)
    return target_path, prices


# ==============================================================================
# STEP 1: MACRO NEWS & MARKET CONTEXT COLLECTION (NO HARD BLOCKING)
# ==============================================================================
def fetch_macro_news_raw(snapshot_path: Path, refresh: bool) -> dict[str, Any]:
    cache_path = snapshot_path / "macro_news_raw.json"
    if cache_path.exists() and not refresh:
        return load_json(cache_path, {})

    print("[MACRO NEWS] fetching 6 verified macro & market news feeds...")
    articles: list[dict[str, str]] = []
    source_counts: dict[str, int] = {}
    headers = {"User-Agent": random.choice(USER_AGENTS), "Accept": "application/xml,text/xml,*/*;q=0.9"}

    for name, url in VERIFIED_MACRO_SOURCES.items():
        try:
            feed = feedparser.parse(url, request_headers=headers)
            entries = feed.entries[:5]
            source_counts[name] = len(entries)
            for entry in entries:
                articles.append(
                    {
                        "source": name,
                        "title": entry.get("title", ""),
                        "summary": re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:280],
                    }
                )
        except Exception:
            source_counts[name] = 0
        time.sleep(0.3)

    payload = {"source_counts": source_counts, "articles": articles}
    write_json(cache_path, payload)
    return payload


def summarize_macro_with_ai(
    macro_raw: dict[str, Any],
    qqq_metrics: dict[str, Any],
    spy_change_pct: float,
    sectors: list[dict[str, Any]],
    snapshot_path: Path,
    ai_config: dict[str, Any],
    refresh: bool,
    skip_ai: bool,
) -> dict[str, Any]:
    cache_path = snapshot_path / "macro_ai_context.json"
    if cache_path.exists() and not refresh:
        return load_json(cache_path, {})

    articles = macro_raw.get("articles", [])
    top_sectors_str = ", ".join(
        f"{s['sector']} (RS {s['relative_strength_1d']:+.2f}%, Breadth {s['breadth_green_pct']}%)"
        for s in sectors[:4]
    )
    weak_sectors_str = ", ".join(
        f"{s['sector']} (RS {s['relative_strength_1d']:+.2f}%, Breadth {s['breadth_green_pct']}%)"
        for s in sectors[-3:]
    )

    if skip_ai or not articles:
        res = {
            "market_regime": "BULLISH" if qqq_metrics.get("above_ema50") else "CAUTION_ROTATION",
            "recommended_size_multiplier": 1.0 if qqq_metrics.get("above_ema50") else 0.5,
            "favored_sectors": [s["sector"] for s in sectors[:3]],
            "macro_brief": "สรุปจากข้อมูลเชิงปริมาณ: ตลาดมีการหมุนกลุ่มอุตสาหกรรม เน้นคัดเฉพาะหุ้นที่แข็งแกร่งกว่าดัชนีหลัก",
        }
        write_json(cache_path, res)
        return res

    news_text = "\n".join(f"- [{a['source']}] {a['title']}: {a['summary']}" for a in articles[:24])
    prompt = f"""You are a Senior US Equity Strategist. Summarize today's macro & sector rotation context for a 4-week swing trading system (target >= +5% return).

[Quantitative Market Data]
- QQQ Close: ${qqq_metrics.get('price')} | EMA20: ${qqq_metrics.get('ema20')} | EMA50: ${qqq_metrics.get('ema50')} | EMA200: ${qqq_metrics.get('ema200')}
- SPY Daily Change: {spy_change_pct:+.2f}%
- Top Quantitative Sectors: {top_sectors_str}
- Weakest Quantitative Sectors: {weak_sectors_str}

[Macro & Market Headlines]
{news_text}

Return JSON ONLY:
{{
  "market_regime": "BULLISH|CAUTION_ROTATION|HIGH_RISK_CRASH",
  "recommended_size_multiplier": 0.5,
  "favored_sectors": ["Top 2-4 GICS sectors where capital is rotating into"],
  "macro_brief": "สรุปสภาวะตลาดและทิศทางเงินหมุนเวียนเป็นภาษาไทย 2-3 ประโยค เพื่อใช้เป็นบริบทตัดสินใจซื้อหุ้นรายตัว"
}}
Note: Even in CAUTION_ROTATION, selective high-RS leaders and structural reversals can be traded with reduced size (0.5x)."""

    base_url = str(ai_config.get("base_url", "")).rstrip("/")
    api_key = str(ai_config.get("api_key", ""))
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": ai_config.get("model", DEFAULT_AI_CONFIG["model"]),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 600,
            },
            timeout=120,
        )
        resp.raise_for_status()
        raw = strip_thinking(resp.json()["choices"][0]["message"]["content"])
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON in Macro AI response")
        parsed = json.loads(match.group())
        mult = max(0.0, min(1.0, float(parsed.get("recommended_size_multiplier", 0.5))))
        res = {
            "market_regime": str(parsed.get("market_regime", "CAUTION_ROTATION")).upper(),
            "recommended_size_multiplier": mult,
            "favored_sectors": parsed.get("favored_sectors", []),
            "macro_brief": parsed.get("macro_brief", ""),
        }
    except Exception as err:
        res = {
            "market_regime": "CAUTION_ROTATION",
            "recommended_size_multiplier": 0.5,
            "favored_sectors": [s["sector"] for s in sectors[:3]],
            "macro_brief": f"AI Macro fallback ({err}): เน้นเทรดเฉพาะกลุ่มที่ Relative Strength แข็งแกร่งกว่า SPY",
        }

    write_json(cache_path, res)
    return res


# ==============================================================================
# STEP 2: FEATURE ENGINEERING & BROAD CANDIDATE EXTRACTION (DATA PREP FOR AI)
# ==============================================================================
def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    relative_strength = gain / loss.replace(0, math.nan)
    return 100 - (100 / (1 + relative_strength))


def grouped_history(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for symbol, frame in prices.groupby("Symbol", sort=False):
        frame = frame.sort_values("Date").copy()
        frame["Date"] = pd.to_datetime(frame["Date"])
        result[str(symbol)] = frame
    return result


def compute_rich_technicals(frame: pd.DataFrame, spy_ret_5d: float, spy_ret_10d: float) -> dict[str, Any]:
    """Extracts complete technical context for AI evaluation without rigid rejection."""
    if len(frame) < 60:
        return {}
    close = frame["Close"]
    open_s = frame["Open"]
    high = frame["High"]
    low = frame["Low"]
    volume = frame["Volume"]

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    vol_sma20 = volume.rolling(20).mean()
    rsi14 = calculate_rsi(close, 14)

    curr_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    curr_vol = float(volume.iloc[-1])
    avg_vol = float(vol_sma20.iloc[-1])

    e9 = float(ema9.iloc[-1])
    e20 = float(ema20.iloc[-1])
    e50 = float(ema50.iloc[-1])
    e200 = float(ema200.iloc[-1])
    e20_5d_ago = float(ema20.iloc[-6])

    # EMA Alignment description
    if curr_close > e9 > e20 > e50 > e200:
        ema_stack = "FULL_BULL_STACK (Price > EMA9 > EMA20 > EMA50 > EMA200)"
    elif curr_close > e20 > e50:
        ema_stack = "SHORT_BULL_STACK (Price > EMA20 > EMA50)"
    elif curr_close > e20 and e20 >= e20_5d_ago:
        ema_stack = "RECLAIMING_EMA20 (Price > EMA20, EMA20 rising)"
    elif curr_close < e20 and curr_close < e50:
        ema_stack = "BEARISH_BELOW_EMA20_50"
    else:
        ema_stack = "CONSOLIDATING"

    high_52w = float(high.max())
    drawdown_pct = round((curr_close / high_52w - 1) * 100, 2) if high_52w > 0 else 0.0
    prior_60d_high = float(high.iloc[-61:-1].max()) if len(frame) >= 61 else high_52w
    dist_to_60d_high_pct = round((curr_close / prior_60d_high - 1) * 100, 2) if prior_60d_high > 0 else 0.0

    low_10d = float(low.iloc[-10:].min())
    low_45d = float(low.iloc[-45:].min()) if len(frame) >= 45 else low_10d
    higher_low_base = low_10d > low_45d * 1.003

    # 10-day Volume Accumulation Ratio (Up-day vol / Down-day vol)
    recent_10 = frame.iloc[-10:]
    up_vol = float(recent_10.loc[recent_10["Close"] >= recent_10["Open"], "Volume"].sum())
    dn_vol = float(recent_10.loc[recent_10["Close"] < recent_10["Open"], "Volume"].sum())
    accum_ratio_10d = round(up_vol / max(dn_vol, 1.0), 2)

    ret_5d = float(curr_close / close.iloc[-6] - 1) * 100
    ret_10d = float(curr_close / close.iloc[-11] - 1) * 100
    rs_5d = round(ret_5d - spy_ret_5d, 2)
    rs_10d = round(ret_10d - spy_ret_10d, 2)

    # Suggested structural stop & 4-week target (+5% minimum)
    swing_stop = round(low_10d * 0.995, 2)
    dist_to_stop_pct = round((curr_close / swing_stop - 1) * 100, 2) if swing_stop > 0 else 5.0
    pullback_entry = round(max(e20, curr_close * 0.975), 2)

    return {
        "price": round(curr_close, 2),
        "pct_change_1d": round((curr_close / prev_close - 1) * 100, 2),
        "ema9": round(e9, 2),
        "ema20": round(e20, 2),
        "ema50": round(e50, 2),
        "ema200": round(e200, 2),
        "ema_stack": ema_stack,
        "ema20_slope_5d_pct": round((e20 / e20_5d_ago - 1) * 100, 2),
        "rsi14": round(float(rsi14.iloc[-1]), 1),
        "rvol": round(curr_vol / avg_vol, 2) if avg_vol > 0 else 1.0,
        "dollar_volume_m": round(curr_close * avg_vol / 1_000_000, 2),
        "drawdown_from_52w_high_pct": drawdown_pct,
        "prior_60d_high": round(prior_60d_high, 2),
        "dist_to_60d_high_pct": dist_to_60d_high_pct,
        "higher_low_base": higher_low_base,
        "accum_ratio_10d": accum_ratio_10d,
        "rs_5d_vs_spy": rs_5d,
        "rs_10d_vs_spy": rs_10d,
        "swing_low_10d": round(low_10d, 2),
        "suggested_stop": swing_stop,
        "dist_to_stop_pct": dist_to_stop_pct,
        "pullback_entry_zone": pullback_entry,
    }


def analyze_sectors(universe: pd.DataFrame, history: dict[str, pd.DataFrame], spy_change_1d: float) -> list[dict[str, Any]]:
    by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in universe.itertuples(index=False):
        frame = history.get(row.Ticker)
        if frame is None or len(frame) < 20:
            continue
        close = frame["Close"]
        vol = frame["Volume"]
        curr_p = float(close.iloc[-1])
        prev_p = float(close.iloc[-2])
        e20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        avg_v = float(vol.rolling(20).mean().iloc[-1])
        by_sector[row.Sector].append(
            {
                "pct_change": (curr_p / prev_p - 1) * 100,
                "above_ema20": curr_p > e20,
                "dollar_vol_m": curr_p * avg_v / 1_000_000,
            }
        )

    sectors = []
    for sector, items in by_sector.items():
        avg_chg = sum(x["pct_change"] for x in items) / len(items)
        breadth_1d = sum(x["pct_change"] > 0 for x in items) / len(items) * 100
        breadth_ema20 = sum(x["above_ema20"] for x in items) / len(items) * 100
        rs_1d = avg_chg - spy_change_1d
        tot_dvol_b = sum(x["dollar_vol_m"] for x in items) / 1000.0
        if avg_chg > 0.3 and breadth_1d >= 58 and rs_1d > 0:
            flow = "STRONG_INFLOW"
        elif avg_chg > 0 and breadth_1d >= 50:
            flow = "MILD_INFLOW"
        elif avg_chg < -0.5 and breadth_1d < 40:
            flow = "OUTFLOW"
        else:
            flow = "NEUTRAL"
        sectors.append(
            {
                "sector": sector,
                "stock_count": len(items),
                "total_dollar_vol_b": round(tot_dvol_b, 2),
                "avg_change_pct": round(avg_chg, 2),
                "relative_strength_1d": round(rs_1d, 2),
                "breadth_green_pct": round(breadth_1d, 1),
                "breadth_above_ema20_pct": round(breadth_ema20, 1),
                "money_flow": flow,
            }
        )
    return sorted(sectors, key=lambda s: s["relative_strength_1d"], reverse=True)


def extract_candidate_pool(
    universe: pd.DataFrame, history: dict[str, pd.DataFrame], spy_ret_5d: float, spy_ret_10d: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Broad quantitative pre-screening to gather rich data packages for AI decision-making.
    Captures: (1) Momentum/Breakout Leaders, (2) Structural Reversals (both Buy Zone & Extended), (3) Core Watchlist.
    Also separates true Bearish Exit Warnings (must close below EMA20 & EMA50).
    """
    pool: list[dict[str, Any]] = []
    bearish_warnings: list[dict[str, Any]] = []
    watchlist_set = set(DEFAULT_WATCHLIST)

    for row in universe.itertuples(index=False):
        frame = history.get(row.Ticker)
        if frame is None or len(frame) < 120:
            continue
        tech = compute_rich_technicals(frame, spy_ret_5d, spy_ret_10d)
        if not tech or tech["dollar_volume_m"] < MIN_DOLLAR_VOL_M:
            continue

        price = tech["price"]
        e20 = tech["ema20"]
        e50 = tech["ema50"]
        e200 = tech["ema200"]
        rvol = tech["rvol"]
        rsi = tech["rsi14"]
        rs10 = tech["rs_10d_vs_spy"]
        dd = tech["drawdown_from_52w_high_pct"]

        # True Bearish Warning: Must be BELOW EMA20 and EMA50 with EMA20 < EMA50 and red candle
        if price < e20 and price < e50 and e20 < e50 and tech["pct_change_1d"] < -0.5 and rvol >= 1.15:
            bearish_warnings.append(
                {
                    "symbol": row.Ticker,
                    "sector": row.Sector,
                    "price": price,
                    "ema20": e20,
                    "ema50": e50,
                    "rvol": rvol,
                    "rs_10d_vs_spy": rs10,
                    "pct_change_1d": tech["pct_change_1d"],
                }
            )

        # Candidate Archetypes (Broad, non-rigid capture for AI to score & decide)
        tags: list[str] = []

        # Archetype A: Uptrend Momentum / Breakout / EMA Pullback Bounce
        if price > e200 and e20 > e50 and price >= e20 * 0.995 and rvol >= 1.15 and rs10 > 0 and rsi <= 72:
            if tech["dist_to_60d_high_pct"] >= -3.0:
                tags.append("BREAKOUT_LEADER")
            else:
                tags.append("UPTREND_PULLBACK")

        # Archetype B: Multi-Week Structural Reversal (includes extended runners like CHRW/HON so AI can advise WAIT_PULLBACK)
        if (
            -55.0 <= dd <= -10.0
            and tech["higher_low_base"]
            and price >= e20
            and tech["ema20_slope_5d_pct"] >= -0.2
            and tech["accum_ratio_10d"] >= 1.20
            and rs10 >= 0
            and 40.0 <= rsi <= 70.0
        ):
            tags.append("STRUCTURAL_REVERSAL")

        # Archetype C: Core Watchlist
        if row.Ticker in watchlist_set:
            tags.append("CORE_WATCHLIST")

        if tags:
            # Pre-rank score purely to cap max candidates sent to local AI if universe explodes
            pre_rank = (
                len(tags) * 15
                + min(20.0, max(0.0, rs10 * 2))
                + min(15.0, rvol * 5)
                + (10.0 if tech["accum_ratio_10d"] >= 1.3 else 0.0)
            )
            pool.append(
                {
                    "symbol": row.Ticker,
                    "sector": row.Sector,
                    "subindustry": row.SubIndustry,
                    "strategy_tags": tags,
                    "pre_rank": round(pre_rank, 1),
                    "technicals": tech,
                }
            )

    pool.sort(key=lambda x: x["pre_rank"], reverse=True)
    bearish_warnings.sort(key=lambda x: x["rs_10d_vs_spy"])
    return pool, bearish_warnings


# ==============================================================================
# STEP 3: ENRICHMENT (FUNDAMENTALS + NEWS + HISTORY) FOR AI DECISION
# ==============================================================================
def audit_fundamentals_cached(
    symbol: str, current_price: float, snapshot_path: Path, refresh: bool
) -> dict[str, Any]:
    fund_path = snapshot_path / "fundamentals" / f"{symbol}.json"
    if fund_path.exists() and not refresh:
        return load_json(fund_path, {})

    try:
        info = yf.Ticker(symbol).info or {}
        fcf = info.get("freeCashflow")
        rev_growth = info.get("revenueGrowth")
        target_mean = info.get("targetMeanPrice")
        forward_pe = info.get("forwardPE")
        trailing_pe = info.get("trailingPE")
        gross_margin = info.get("grossMargins")

        upside_pct = None
        if target_mean and current_price > 0:
            upside_pct = round(((float(target_mean) - current_price) / current_price) * 100, 1)

        result = {
            "fcf_b": round(float(fcf) / 1e9, 2) if fcf is not None else None,
            "rev_growth_pct": round(float(rev_growth) * 100, 1) if rev_growth is not None else None,
            "gross_margin_pct": round(float(gross_margin) * 100, 1) if gross_margin is not None else None,
            "trailing_pe": round(float(trailing_pe), 1) if trailing_pe is not None else None,
            "forward_pe": round(float(forward_pe), 1) if forward_pe is not None else None,
            "analyst_target_mean": round(float(target_mean), 2) if target_mean is not None else None,
            "analyst_upside_pct": upside_pct,
        }
    except Exception as err:
        result = {"error": str(err)}

    write_json(fund_path, result)
    time.sleep(0.2)
    return result


def fetch_news_cached(symbol: str, snapshot_path: Path, refresh: bool) -> list[dict[str, Any]]:
    news_path = snapshot_path / "news" / f"{symbol}.json"
    if news_path.exists() and not refresh:
        return load_json(news_path, [])

    cleaned: list[dict[str, Any]] = []
    try:
        raw_news = yf.Ticker(symbol).news or []
        for article in raw_news[:5]:
            content = article.get("content", article)
            title = content.get("title") or article.get("title") or ""
            if title:
                cleaned.append(
                    {
                        "title": title,
                        "summary": (content.get("summary") or article.get("summary") or "")[:450],
                        "publisher": (
                            (content.get("provider") or {}).get("displayName")
                            or article.get("publisher")
                            or "Yahoo Finance"
                        ),
                    }
                )
    except Exception:
        pass

    if not cleaned:
        try:
            rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
            feed = feedparser.parse(rss_url, request_headers={"User-Agent": random.choice(USER_AGENTS)})
            for entry in feed.entries[:5]:
                cleaned.append(
                    {
                        "title": entry.get("title", ""),
                        "summary": re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:450],
                        "publisher": "Yahoo RSS",
                    }
                )
        except Exception:
            pass

    write_json(news_path, cleaned)
    time.sleep(DELAY_BETWEEN_NEWS_REQUESTS)
    return cleaned


def load_recent_history(limit: int = 20) -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    rows = []
    with HISTORY_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def get_history_appearances(history: list[dict[str, Any]], current_date: str) -> dict[str, int]:
    counts: dict[str, set[str]] = defaultdict(set)
    for run in history:
        m_date = run.get("market_date")
        if not m_date or m_date == current_date:
            continue
        for c in run.get("candidates", []):
            if c.get("decision") in {"STRONG_BUY", "BUY", "WAIT_PULLBACK", "WATCH"} or c.get("direction") == "bullish":
                counts[c["symbol"]].add(m_date)
    return {sym: len(dates) for sym, dates in counts.items()}


# ==============================================================================
# STEP 4: AI DECISION & SCORING ENGINE (AI MAKES THE CALL)
# ==============================================================================
def evaluate_candidate_with_ai(
    candidate: dict[str, Any],
    sector_info: dict[str, Any],
    macro_ctx: dict[str, Any],
    ai_config: dict[str, Any],
    snapshot_path: Path,
) -> dict[str, Any]:
    """Sends complete 4-dimensional data package to Local AI to score (0-100) and decide action."""
    symbol = candidate["symbol"]
    tech = candidate["technicals"]
    fund = candidate["fundamentals"]
    news = candidate["news"]
    hist_days = candidate["history_days"]

    data_packet = {
        "symbol": symbol,
        "sector": candidate["sector"],
        "subindustry": candidate["subindustry"],
        "strategy_tags": candidate["strategy_tags"],
        "history_appearances_last_5d": hist_days,
        "macro_context": {
            "market_regime": macro_ctx.get("market_regime"),
            "recommended_size_multiplier": macro_ctx.get("recommended_size_multiplier"),
            "favored_sectors": macro_ctx.get("favored_sectors"),
            "macro_brief": macro_ctx.get("macro_brief"),
        },
        "sector_flow": sector_info,
        "technicals": tech,
        "fundamentals": fund,
        "recent_news": news,
    }

    packet_hash = hashlib.sha256(
        json.dumps(data_packet, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(ai_config.get("model", "local")))
    cache_path = snapshot_path / "ai_decisions" / model_slug / f"{symbol}_{packet_hash}.json"
    if cache_path.exists():
        return load_json(cache_path, {})

    prompt = f"""You are a Senior Quantitative & Swing Trade Portfolio Manager.
Your objective is to select S&P 500 stocks capable of rising **>= +5.0% within the next 4 weeks** with controlled downside risk.

Evaluate ALL 4 dimensions provided in the JSON data packet below and make the FINAL trading decision and score (0-100) yourself. Do NOT reject stocks just because the broad market is in CAUTION_ROTATION; instead, evaluate whether this stock's relative strength, sector money flow, technical base/momentum, fundamentals, and news catalysts justify buying now, waiting for a pullback, watching, or rejecting.

[COMPLETE STOCK DATA PACKET]
{json.dumps(data_packet, indent=2, ensure_ascii=False)}

[DECISION GUIDELINES]
- **STRONG_BUY** (Score 80-100): High probability of >= +5% in 4 weeks. Strong RS vs SPY, supportive sector flow or catalyst, healthy fundamentals (positive FCF / upside), tight risk (dist_to_stop_pct <= 7.5%), no red flags.
- **BUY** (Score 68-79): Good setup for >= +5% in 4 weeks, acceptable risk, minor headwind (e.g. market caution -> adjust size_multiplier to 0.5).
- **WAIT_PULLBACK** (Score 65-85): Strong trend/reversal winner, but price is currently extended too far above EMA20 or stop loss (`dist_to_stop_pct > 7.5%`). Recommend buying on pullback near `pullback_entry_zone`.
- **WATCH** (Score 50-67): Developing base or mixed signals; monitor for volume breakout or sector confirmation.
- **REJECT** (Score 0-49): Value trap (negative FCF & collapsing revenue), bearish EMA breakdown, severe negative news/lawsuit/earnings miss, or poor risk/reward.

Return JSON ONLY with these exact keys:
{{
  "ai_score": 75,
  "decision": "STRONG_BUY|BUY|WAIT_PULLBACK|WATCH|REJECT",
  "size_multiplier": 0.5,
  "recommended_entry": {tech['price']},
  "recommended_stop": {tech['suggested_stop']},
  "target_4w": {round(tech['price'] * 1.06, 2)},
  "confidence_4w_5pct": "HIGH|MEDIUM|LOW",
  "key_strengths": ["1-2 short bullet strengths"],
  "key_risks": ["1-2 short bullet risks"],
  "reasoning_th": "สรุปเหตุผลการให้คะแนนและการตัดสินใจเป็นภาษาไทย 2-3 ประโยค ครอบคลุมกราฟ พื้นฐาน กระแสกลุ่ม และข่าว"
}}"""

    base_url = str(ai_config.get("base_url", "")).rstrip("/")
    api_key = str(ai_config.get("api_key", ""))
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": ai_config.get("model", DEFAULT_AI_CONFIG["model"]),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.15,
                "max_tokens": 750,
            },
            timeout=150,
        )
        resp.raise_for_status()
        raw = strip_thinking(resp.json()["choices"][0]["message"]["content"])
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError("AI response did not contain valid JSON")
        parsed = json.loads(match.group())

        score = max(0, min(100, int(parsed.get("ai_score", 50))))
        decision = str(parsed.get("decision", "WATCH")).upper()
        if decision not in {"STRONG_BUY", "BUY", "WAIT_PULLBACK", "WATCH", "REJECT"}:
            decision = "WATCH"
        size_mult = max(0.0, min(1.0, float(parsed.get("size_multiplier", 0.5))))
        if decision == "REJECT":
            size_mult = 0.0

        entry = float(parsed.get("recommended_entry") or tech["price"])
        stop = float(parsed.get("recommended_stop") or tech["suggested_stop"])
        min_target = round(entry * (1 + TARGET_RETURN_PCT / 100.0), 2)
        target = round(max(float(parsed.get("target_4w") or min_target), min_target), 2)

        result = {
            "ai_score": score,
            "decision": decision,
            "size_multiplier": size_mult,
            "recommended_entry": round(entry, 2),
            "recommended_stop": round(stop, 2),
            "target_4w": target,
            "confidence_4w_5pct": str(parsed.get("confidence_4w_5pct", "MEDIUM")).upper(),
            "key_strengths": parsed.get("key_strengths", []),
            "key_risks": parsed.get("key_risks", []),
            "reasoning_th": parsed.get("reasoning_th", ""),
            "ai_status": "OK",
        }
    except Exception as err:
        # Fallback only if AI server is offline or --skip-ai is used
        score = min(100, int(candidate["pre_rank"] + 25))
        decision = "WAIT_PULLBACK" if tech["dist_to_stop_pct"] > 7.5 else ("BUY" if score >= 65 else "WATCH")
        result = {
            "ai_score": score,
            "decision": decision,
            "size_multiplier": macro_ctx.get("recommended_size_multiplier", 0.5),
            "recommended_entry": tech["pullback_entry_zone"] if decision == "WAIT_PULLBACK" else tech["price"],
            "recommended_stop": tech["suggested_stop"],
            "target_4w": round(tech["price"] * 1.06, 2),
            "confidence_4w_5pct": "MEDIUM",
            "key_strengths": candidate["strategy_tags"],
            "key_risks": ["AI fallback mode"],
            "reasoning_th": f"ประเมินจากข้อมูลเชิงปริมาณเบื้องต้น ({err})",
            "ai_status": "FALLBACK",
        }

    write_json(cache_path, result)
    return result


# ==============================================================================
# STEP 5: REPORT GENERATION (ROOT FOLDER + DAILY SNAPSHOT) & HISTORY
# ==============================================================================
def append_history(market_date: str, evaluated: list[dict[str, Any]]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    compact = {
        "market_date": market_date,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "candidates": [
            {
                "symbol": item["symbol"],
                "direction": "bullish",
                "decision": item["ai_decision"]["decision"],
                "ai_score": item["ai_decision"]["ai_score"],
                "strategy_tags": item["strategy_tags"],
            }
            for item in evaluated
        ],
    }
    existing = load_recent_history()
    existing = [run for run in existing if run.get("market_date") != market_date]
    with HISTORY_PATH.open("w", encoding="utf-8") as handle:
        for run in [*existing, compact]:
            handle.write(json.dumps(run, ensure_ascii=False) + "\n")


def export_all_outputs(
    snapshot_path: Path,
    market_date: str,
    qqq_metrics: dict[str, Any],
    spy_change_1d: float,
    macro_ctx: dict[str, Any],
    sectors: list[dict[str, Any]],
    evaluated: list[dict[str, Any]],
    bearish_warnings: list[dict[str, Any]],
) -> None:
    # Compute position sizing from AI's recommended entry, stop, and size_multiplier
    for item in evaluated:
        dec = item["ai_decision"]
        entry = dec["recommended_entry"]
        stop = dec["recommended_stop"]
        target = dec["target_4w"]
        mult = dec["size_multiplier"]

        risk_per_share = max(entry - stop, 0.01)
        risk_pct = round((risk_per_share / entry) * 100, 2) if entry > 0 else 0.0
        est_return_pct = round((target / entry - 1) * 100, 2) if entry > 0 else 0.0
        effective_risk = RISK_CAPITAL * mult
        shares = int(effective_risk / risk_per_share) if effective_risk > 0 else 0

        item["trade_plan"] = {
            "entry": entry,
            "stop_loss": stop,
            "target_4w": target,
            "est_return_pct": est_return_pct,
            "risk_pct": risk_pct,
            "size_multiplier": mult,
            "effective_risk_usd": round(effective_risk, 2),
            "recommended_shares": shares,
            "position_value_usd": round(shares * entry, 2),
        }

    # Sort by Confidence (HIGH > MEDIUM > LOW) first, then by AI Score descending
    confidence_rank = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}
    evaluated.sort(
        key=lambda x: (
            confidence_rank.get(str(x["ai_decision"].get("confidence_4w_5pct", "MEDIUM")).upper(), 99),
            -int(x["ai_decision"].get("ai_score", 0)),
        )
    )
    payload = {
        "market_date": market_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "objective": "AI-Driven S&P 500 Swing Scanner (Target >= +5% in 4 Weeks)",
        "risk_capital_base_usd": RISK_CAPITAL,
        "market_overview": {
            "qqq": qqq_metrics,
            "spy_change_1d_pct": round(spy_change_1d, 2),
            "macro_ai_context": macro_ctx,
        },
        "sectors": sectors,
        "ai_evaluated_candidates": evaluated,
        "bearish_exit_warnings": bearish_warnings,
    }

    write_json(snapshot_path / "merged_scan_results.json", payload)
    write_json(TODAY_JSON_PATH, payload)

    # Generate External Copy-Paste Prompt for Chat AI (contains full data packet of top candidates)
    prompt_lines = [
        "คุณคือผู้เชี่ยวชาญด้านการลงทุนสไตล์ Swing Trade (Quantitative & Fundamental & News Analyst)",
        f"ช่วยวิเคราะห์และจัดลำดับหุ้น S&P 500 ประจำวันที่ {market_date} เพื่อหาหุ้นที่มีโอกาสปรับตัวขึ้น >= +5% ใน 4 สัปดาห์ข้างหน้า",
        "",
        f"บริบทตลาดภาพรวม: Regime = {macro_ctx.get('market_regime')} | QQQ = ${qqq_metrics.get('price')} (EMA50 = ${qqq_metrics.get('ema50')})",
        f"สรุปมหภาค: {macro_ctx.get('macro_brief')}",
        "",
        "ข้อมูลหุ้นที่ผ่านการคัดกรองเบื้องต้น (กราฟ + งบการเงิน + กระแสกลุ่ม + ข่าว):",
        json.dumps(
            [
                {
                    "symbol": c["symbol"],
                    "sector": c["sector"],
                    "tags": c["strategy_tags"],
                    "technicals": c["technicals"],
                    "fundamentals": c["fundamentals"],
                    "news": c["news"],
                }
                for c in evaluated[:15]
            ],
            indent=2,
            ensure_ascii=False,
        ),
    ]
    TODAY_PROMPT_PATH.write_text("\n".join(prompt_lines), encoding="utf-8")

    # Generate Markdown Report in Root Folder
    actionable = [
        c for c in evaluated if c["ai_decision"]["decision"] in {"STRONG_BUY", "BUY", "WAIT_PULLBACK"}
    ]

    lines = [
        "# 🤖 AI-Driven S&P 500 Swing Scan Report (Target: >= +5% in 4 Weeks)",
        "",
        f"- **Market Session:** `{market_date}` | **Generated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Market Regime:** `{macro_ctx.get('market_regime')}` | **QQQ:** `${qqq_metrics.get('price')}` (EMA50: `${qqq_metrics.get('ema50')}`) | **Base Size Multiplier:** `{macro_ctx.get('recommended_size_multiplier')}x`",
        f"- **Favored Sectors (AI):** `{', '.join(macro_ctx.get('favored_sectors', [])) or 'N/A'}`",
        f"- **Macro Brief:** {macro_ctx.get('macro_brief', '')}",
        "",
        "## 🎯 AI Scored & Ranked Candidates (4-Week Swing Setup)",
        "",
        "| Symbol | Confident | AI Score | AI Decision | Entry | 4W Target | Est. Return | Stop Loss | Risk % | Size | Shares | Strategy Tags |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for c in evaluated:
        dec = c["ai_decision"]
        tp = c["trade_plan"]
        conf = str(dec.get("confidence_4w_5pct", "MEDIUM")).upper()
        lines.append(
            f"| **{c['symbol']}** | `{conf}` | **{dec['ai_score']}** | `{dec['decision']}` | "
            f"${tp['entry']:.2f} | ${tp['target_4w']:.2f} | +{tp['est_return_pct']:.1f}% | "
            f"${tp['stop_loss']:.2f} | {tp['risk_pct']:.1f}% | {tp['size_multiplier']}x | "
            f"{tp['recommended_shares']} | {', '.join(c['strategy_tags'])} |"
        )

    if actionable:
        lines.extend(["", "## 📋 AI Detailed Trade Plans (STRONG_BUY / BUY / WAIT_PULLBACK)", ""])
        for c in actionable:
            dec = c["ai_decision"]
            tp = c["trade_plan"]
            tech = c["technicals"]
            fund = c["fundamentals"]
            lines.extend(
                [
                    f"### {c['symbol']} ({c['sector']}) — `{dec['decision']}` | AI Score: **{dec['ai_score']}/100** (4W +5% Conf: `{dec['confidence_4w_5pct']}`)",
                    f"- **Trade Plan:** Entry `${tp['entry']:.2f}` | 4W Target `${tp['target_4w']:.2f}` (`+{tp['est_return_pct']:.1f}%`) | Stop `${tp['stop_loss']:.2f}` (`-{tp['risk_pct']:.1f}%`) | Buy **`{tp['recommended_shares']} shares`** (`${tp['position_value_usd']:,.2f}`, Size `{tp['size_multiplier']}x`)",
                    f"- **Technicals:** `{tech['ema_stack']}` | RVOL `{tech['rvol']}x` | 10D RS `{tech['rs_10d_vs_spy']:+.2f}%` | Accum Ratio `{tech['accum_ratio_10d']}x` | 52W Drop `{tech['drawdown_from_52w_high_pct']}%`",
                    f"- **Fundamentals:** FCF `${fund.get('fcf_b')}B` | Rev Growth `{fund.get('rev_growth_pct')}%` | Fwd P/E `{fund.get('forward_pe')}` | Analyst Target `${fund.get('analyst_target_mean')}` (`{fund.get('analyst_upside_pct')}%` upside)",
                    f"- **AI Reasoning:** {dec['reasoning_th']}",
                    "",
                ]
            )

    if bearish_warnings:
        lines.extend(
            [
                "## 🚨 True Bearish Exit Warnings (Closed Below EMA20 & EMA50)",
                "",
                "| Symbol | Sector | Price | EMA20 | EMA50 | 1D Chg | RVOL | 10D RS |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for w in bearish_warnings[:20]:
            lines.append(
                f"| {w['symbol']} | {w['sector']} | ${w['price']:.2f} | ${w['ema20']:.2f} | "
                f"${w['ema50']:.2f} | {w['pct_change_1d']:+.2f}% | {w['rvol']}x | {w['rs_10d_vs_spy']:+.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 🧭 S&P 500 Sector Money Flow",
            "",
            "| Sector | Dollar Vol ($B) | 1D RS vs SPY | Green Breadth | >EMA20 Breadth | Flow |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for s in sectors:
        lines.append(
            f"| {s['sector']} | ${s['total_dollar_vol_b']:.1f}B | {s['relative_strength_1d']:+.2f}% | "
            f"{s['breadth_green_pct']:.1f}% | {s['breadth_above_ema20_pct']:.1f}% | {s['money_flow']} |"
        )

    report_text = "\n".join(lines) + "\n"
    (snapshot_path / "merged_scan_report.md").write_text(report_text, encoding="utf-8")
    TODAY_MD_PATH.write_text(report_text, encoding="utf-8")

    print(f"[RESULT] Today Report (Root) : {TODAY_MD_PATH}")
    print(f"[RESULT] Today JSON (Root)   : {TODAY_JSON_PATH}")
    print(f"[RESULT] AI Prompt (Root)    : {TODAY_PROMPT_PATH}")


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Redownload daily prices, fundamentals, news, and re-run AI decisions.",
    )
    parser.add_argument(
        "--skip-ai",
        action="store_true",
        help="Skip Local AI calls and use quantitative fallback scoring.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=30,
        help="Maximum number of pre-screened candidates to enrich and send to Local AI.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    universe = load_universe()
    snapshot_path, prices = create_or_load_snapshot(universe, args.refresh)
    metadata = load_json(snapshot_path / "metadata.json", {})
    market_date = str(metadata["market_date"])
    history = grouped_history(prices)

    # Benchmark context (SPY & QQQ)
    spy = history.get("SPY")
    qqq = history.get("QQQ")
    spy_change_1d = float(spy["Close"].iloc[-1] / spy["Close"].iloc[-2] - 1) * 100 if spy is not None and len(spy) >= 2 else 0.0
    spy_ret_5d = float(spy["Close"].iloc[-1] / spy["Close"].iloc[-6] - 1) * 100 if spy is not None and len(spy) >= 6 else 0.0
    spy_ret_10d = float(spy["Close"].iloc[-1] / spy["Close"].iloc[-11] - 1) * 100 if spy is not None and len(spy) >= 11 else 0.0

    qqq_metrics: dict[str, Any] = {}
    if qqq is not None and len(qqq) >= 50:
        q_close = float(qqq["Close"].iloc[-1])
        q_e20 = float(qqq["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        q_e50 = float(qqq["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
        q_e200 = float(qqq["Close"].ewm(span=200, adjust=False).mean().iloc[-1])
        qqq_metrics = {
            "price": round(q_close, 2),
            "ema20": round(q_e20, 2),
            "ema50": round(q_e50, 2),
            "ema200": round(q_e200, 2),
            "above_ema50": q_close > q_e50,
        }

    print("[STEP 1/4] Collecting macro news & sector money flow context")
    sectors = analyze_sectors(universe, history, spy_change_1d)
    macro_raw = fetch_macro_news_raw(snapshot_path, args.refresh)
    macro_ctx = summarize_macro_with_ai(
        macro_raw, qqq_metrics, spy_change_1d, sectors, snapshot_path, config["ai"], args.refresh, args.skip_ai
    )

    print("[STEP 2/4] Extracting quantitative candidate pool (no rigid rejections)")
    pool, bearish_warnings = extract_candidate_pool(universe, history, spy_ret_5d, spy_ret_10d)
    selected = pool[: max(1, args.max_candidates)]
    print(f"  -> Pre-screened {len(pool)} candidates; enriching top {len(selected)} for AI evaluation")

    print("[STEP 3/4] Enriching fundamentals, news & history, then sending to AI for scoring & decision")
    recent_history = load_recent_history()
    hist_counts = get_history_appearances(recent_history, market_date)
    sector_map = {s["sector"]: s for s in sectors}

    evaluated: list[dict[str, Any]] = []
    for idx, cand in enumerate(selected, 1):
        sym = cand["symbol"]
        print(f"  [{idx}/{len(selected)}] {sym} ({', '.join(cand['strategy_tags'])})")
        cand["fundamentals"] = audit_fundamentals_cached(
            sym, cand["technicals"]["price"], snapshot_path, args.refresh
        )
        cand["news"] = fetch_news_cached(sym, snapshot_path, args.refresh)
        cand["history_days"] = hist_counts.get(sym, 0)

        if args.skip_ai:
            cand["ai_decision"] = {
                "ai_score": min(100, int(cand["pre_rank"] + 25)),
                "decision": "WAIT_PULLBACK" if cand["technicals"]["dist_to_stop_pct"] > 7.5 else "BUY",
                "size_multiplier": macro_ctx.get("recommended_size_multiplier", 0.5),
                "recommended_entry": cand["technicals"]["price"],
                "recommended_stop": cand["technicals"]["suggested_stop"],
                "target_4w": round(cand["technicals"]["price"] * 1.06, 2),
                "confidence_4w_5pct": "MEDIUM",
                "key_strengths": cand["strategy_tags"],
                "key_risks": ["Skipped AI"],
                "reasoning_th": "ข้ามการเรียกใช้ Local AI (--skip-ai)",
                "ai_status": "SKIPPED",
            }
        else:
            cand["ai_decision"] = evaluate_candidate_with_ai(
                cand,
                sector_map.get(cand["sector"], {}),
                macro_ctx,
                config["ai"],
                snapshot_path,
            )
        evaluated.append(cand)

    print("[STEP 4/4] Generating AI-ranked reports in root folder & updating history")
    export_all_outputs(
        snapshot_path,
        market_date,
        qqq_metrics,
        spy_change_1d,
        macro_ctx,
        sectors,
        evaluated,
        bearish_warnings,
    )
    append_history(market_date, evaluated)

    print("\nTop AI-Ranked 4-Week Swing Candidates:")
    for item in evaluated[:10]:
        dec = item["ai_decision"]
        tp = item["trade_plan"]
        print(
            f"  {item['symbol']:<7} score={dec['ai_score']:>3} decision={dec['decision']:<13} "
            f"entry=${tp['entry']:<7} target4w=${tp['target_4w']:<7} (+{tp['est_return_pct']:>4.1f}%) "
            f"shares={tp['recommended_shares']:>3}"
        )
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())