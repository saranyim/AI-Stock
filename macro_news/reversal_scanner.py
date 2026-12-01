import os
import re
import json
import time
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import feedparser

warnings.filterwarnings("ignore")
try:
    yf.set_tz_cache_location("/tmp/yf_cache")
except Exception:
    pass

# ==============================================================================
# CONFIGURATION & PARAMETERS
# ==============================================================================
CONFIG_PATH = "config.json"
SP500_CSV_PATH = "sp500_companies.csv"
OUTPUT_MD_PATH = "reversal_watchlist.md"
OUTPUT_JSON_PATH = "reversal_candidates.json"

RISK_CAPITAL = 20.0           # ความเสี่ยงสูงสุดต่อ 1 เทรด ($) ปรับให้เหมาะกับงบเติมรายเดือน
MIN_DOLLAR_VOL = 10_000_000   # สภาพคล่องขั้นต่ำ $10M/วัน
BATCH_SIZE = 50               # โหลดข้อมูลทีละ 50 หุ้น

# ==============================================================================
# 1. LOAD CONFIG & S&P 500 UNIVERSE
# ==============================================================================
def load_config(path: str = CONFIG_PATH) -> dict:
    if not os.path.exists(path):
        return {
            "ai": {
                "base_url": "http://localhost:11434/v1",
                "api_key": "ollama",
                "model": "qwen2.5:7b"
            }
        }
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sp500_universe(csv_path: str = SP500_CSV_PATH) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        print(f"❌ ไม่พบไฟล์ '{csv_path}' กรุณาวางไฟล์ไว้ในโฟลเดอร์เดียวกัน")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    sym_col = "Symbol" if "Symbol" in df.columns else "Ticker"
    sec_col = "GICS Sector" if "GICS Sector" in df.columns else ("Sector" if "Sector" in df.columns else None)

    df["Ticker"] = df[sym_col].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df["Sector"] = df[sec_col].astype(str).str.strip() if sec_col else "Unknown"
    return df[["Ticker", "Sector"]].drop_duplicates(subset=["Ticker"])


# ==============================================================================
# 2. STRUCTURAL REVERSAL ENGINE (MULTI-WEEK BASE + ACCUMULATION)
# ==============================================================================
def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def download_batch_history(tickers: list, period: str = "1y") -> dict:
    data_map = {}
    all_symbols = list(set(tickers + ["SPY"]))

    for i in range(0, len(all_symbols), BATCH_SIZE):
        chunk = all_symbols[i:i + BATCH_SIZE]
        print(f"   ⏳ กำลังโหลดข้อมูลราคาชุดที่ {i // BATCH_SIZE + 1}/{(len(all_symbols) - 1) // BATCH_SIZE + 1} ({len(chunk)} หุ้น)...")
        for _ in range(2):
            try:
                raw = yf.download(
                    chunk,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    progress=False,
                    threads=True
                )
                if raw.empty:
                    time.sleep(1.5)
                    continue

                if len(chunk) == 1:
                    sym = chunk[0]
                    df_sym = raw.copy()
                    if isinstance(df_sym.columns, pd.MultiIndex):
                        df_sym.columns = df_sym.columns.get_level_values(0)
                    data_map[sym] = df_sym.dropna(how="all")
                else:
                    for sym in chunk:
                        if sym in raw.columns.get_level_values(0):
                            df_sym = raw[sym].dropna(how="all")
                            if not df_sym.empty:
                                data_map[sym] = df_sym
                break
            except Exception:
                time.sleep(2.0)
        time.sleep(0.4)

    return data_map


def evaluate_daytime_order_timing(
    curr_price: float,
    prev_close: float,
    ema9: float,
    ema20: float,
    ema50: float,
    rsi: float,
    up_down_vol_ratio: float,
    swing_low: float
) -> dict:
    """
    ประเมินจังหวะเข้าซื้อจากโครงสร้างฐาน (ไม่สนว่าวันนี้เขียวหรือแดง ตราบใดที่ฐานไม่หลุด)
    """
    stop_loss = round(swing_low * 0.995, 2)
    dist_from_ema20_pct = ((curr_price - ema20) / ema20) * 100
    max_chase_price = round(ema20 * 1.045, 2)

    # กรณีที่ 1: ราคาดีดหนีฐาน EMA20 ไปไกลแล้ว (> 4.0%) -> ตั้งดักย่อโซน EMA9/20
    if dist_from_ema20_pct > 4.0 or rsi > 62.0:
        ideal_limit = round(max(ema9, ema20 * 1.01), 2)
        risk_per_share = ideal_limit - stop_loss
        risk_pct = round((risk_per_share / ideal_limit) * 100, 2)
        shares = max(1, int(RISK_CAPITAL / risk_per_share)) if risk_per_share > 0 else 0

        return {
            "timing_status": "⏳ WAIT PULLBACK (ตั้งดักย่อ)",
            "order_type": "LIMIT BUY (ดักย่อโซน EMA9/20)",
            "limit_entry": ideal_limit,
            "max_chase": max_chase_price,
            "stop_loss": stop_loss,
            "risk_pct": risk_pct,
            "shares": shares,
            "tp1": round(max(ema50, ideal_limit * 1.12), 2),
            "timing_reason": f"โครงสร้างกลับตัวสมบูรณ์ แต่ราคาวิ่งห่างฐาน EMA20 ไป +{dist_from_ema20_pct:.1f}% แนะนำตั้ง Limit ดักย่อที่ ${ideal_limit}"
        }

    # กรณีที่ 2: อยู่ในโซนฐานกลับตัว (ใกล้ EMA20 ไม่เกิน +4.0% และมีแรงสะสม 10 วันชัดเจน) -> ตั้ง Limit ซื้อได้เลย
    is_pullback_day = curr_price < prev_close
    ideal_limit = round(curr_price * 0.998 if is_pullback_day else max(ema20 * 1.003, curr_price * 0.996), 2)
    risk_per_share = ideal_limit - stop_loss
    risk_pct = round((risk_per_share / ideal_limit) * 100, 2)
    shares = max(1, int(RISK_CAPITAL / risk_per_share)) if risk_per_share > 0 else 0

    day_note = "กำลังย่อพักตัวบนฐาน (จังหวะดี)" if is_pullback_day else "กำลังไต่ระดับเหนือฐาน"
    return {
        "timing_status": "✅ BUY ZONE (ตั้ง Limit ล่วงหน้า)",
        "order_type": "LIMIT BUY (GTC / Day)",
        "limit_entry": ideal_limit,
        "max_chase": max_chase_price,
        "stop_loss": stop_loss,
        "risk_pct": risk_pct,
        "shares": shares,
        "tp1": round(max(ema50, ideal_limit * 1.12), 2),
        "timing_reason": f"{day_note} ห่าง EMA20 เพียง +{dist_from_ema20_pct:.1f}% และมีแรงซื้อสะสม 10 วัน (Up/Down Vol {up_down_vol_ratio}x) ตั้ง Limit ที่ ${ideal_limit}"
    }


def scan_technical_reversals(universe_df: pd.DataFrame, price_map: dict) -> list:
    spy_df = price_map.get("SPY")
    spy_ret_10d = 0.0
    if spy_df is not None and len(spy_df) >= 11:
        spy_ret_10d = ((spy_df["Close"].iloc[-1] - spy_df["Close"].iloc[-11]) / spy_df["Close"].iloc[-11]) * 100

    sector_stats = {}
    sector_above_ema20 = {sec: [] for sec in universe_df["Sector"].unique()}

    for _, row in universe_df.iterrows():
        sym, sec = row["Ticker"], row["Sector"]
        df = price_map.get(sym)
        if df is None or len(df) < 50:
            continue
        ema20 = df["Close"].ewm(span=20, adjust=False).mean().iloc[-1]
        sector_above_ema20[sec].append(1 if df["Close"].iloc[-1] > ema20 else 0)

    for sec, flags in sector_above_ema20.items():
        sector_stats[sec] = round((sum(flags) / len(flags)) * 100, 1) if flags else 0.0

    candidates = []
    for _, row in universe_df.iterrows():
        sym, sec = row["Ticker"], row["Sector"]
        df = price_map.get(sym)
        if df is None or len(df) < 120:
            continue

        try:
            close_s = df["Close"]
            low_s = df["Low"]
            high_s = df["High"]
            vol_s = df["Volume"]

            curr_price = float(close_s.iloc[-1])
            prev_close = float(close_s.iloc[-2])
            high_52w = float(high_s.max())
            drawdown_pct = ((curr_price - high_52w) / high_52w) * 100

            # Moving Averages & Slope
            ema9_s = close_s.ewm(span=9, adjust=False).mean()
            ema20_s = close_s.ewm(span=20, adjust=False).mean()
            ema50_s = close_s.ewm(span=50, adjust=False).mean()

            ema9 = float(ema9_s.iloc[-1])
            ema20 = float(ema20_s.iloc[-1])
            ema20_5d_ago = float(ema20_s.iloc[-6])
            ema50 = float(ema50_s.iloc[-1])

            rsi_s = calculate_rsi(close_s, 14)
            curr_rsi = float(rsi_s.iloc[-1])

            # สภาพคล่องตัวเงินเฉลี่ย 20 วัน
            vol_sma20 = float(vol_s.rolling(20).mean().iloc[-1])
            dollar_vol = curr_price * vol_sma20
            if dollar_vol < MIN_DOLLAR_VOL:
                continue

            # 1. กรอบการปรับฐาน: ลงมาจาก High 12% ถึง 55%
            if not (-55.0 <= drawdown_pct <= -12.0):
                continue

            # 2. โครงสร้าง Higher Low ระดับสัปดาห์ (ฐาน 10 วันล่าสุด ต้องสูงกว่าจุดต่ำสุดรอบ 45 วัน)
            low_10d = float(low_s.iloc[-10:].min())
            low_45d = float(low_s.iloc[-45:].min())
            if low_10d <= low_45d * 1.005:
                continue

            # 3. เส้น EMA20 ต้องหยุดลงและเริ่มโค้งขึ้น (ไม่รับมีดตอนเส้นยังปักหัวลง)
            if ema20 < ema20_5d_ago * 0.998:
                continue

            # 4. ราคายืนเหนือเส้น EMA20 ได้อย่างมั่นคง (ยอมให้ย่อพักตัวปิดแดงได้ ตราบใดที่ไม่หลุด EMA20)
            if curr_price < ema20:
                continue

            # 5. RSI อยู่ในโซนฟื้นตัวต้น-กลางรอบ (42 - 66)
            if not (42.0 <= curr_rsi <= 66.0):
                continue

            # 6. การสะสมของเงินสถาบันในรอบ 10 วัน (Multi-Day Accumulation แทน RVOL วันเดียว)
            recent_10 = df.iloc[-10:]
            up_vol = float(recent_10[recent_10["Close"] >= recent_10["Open"]]["Volume"].sum())
            down_vol = float(recent_10[recent_10["Close"] < recent_10["Open"]]["Volume"].sum())
            up_down_vol_ratio = round(up_vol / max(down_vol, 1.0), 2)

            # ต้องมีวอลุ่มฝั่งซื้อสะสมมากกว่าฝั่งขายในรอบ 10 วัน อย่างน้อย 1.25 เท่า
            if up_down_vol_ratio < 1.25:
                continue

            # Relative Strength เทียบ SPY รอบ 10 วัน
            ret_10d = ((curr_price - float(close_s.iloc[-11])) / float(close_s.iloc[-11])) * 100
            rs_vs_spy = round(ret_10d - spy_ret_10d, 2)
            if rs_vs_spy < 0:
                continue

            timing_plan = evaluate_daytime_order_timing(
                curr_price=curr_price,
                prev_close=prev_close,
                ema9=ema9,
                ema20=ema20,
                ema50=ema50,
                rsi=round(curr_rsi, 1),
                up_down_vol_ratio=up_down_vol_ratio,
                swing_low=low_10d
            )

            if timing_plan["risk_pct"] <= 0.5 or timing_plan["risk_pct"] > 8.5:
                continue

            candidates.append({
                "symbol": sym,
                "sector": sec,
                "sector_breadth": sector_stats.get(sec, 0.0),
                "price": round(curr_price, 2),
                "drawdown_pct": round(drawdown_pct, 2),
                "ema9": round(ema9, 2),
                "ema20": round(ema20, 2),
                "ema50": round(ema50, 2),
                "rsi": round(curr_rsi, 1),
                "acc_vol_ratio": up_down_vol_ratio,
                "dollar_vol_m": round(dollar_vol / 1_000_000, 1),
                "rs_vs_spy": rs_vs_spy,
                **timing_plan
            })
        except Exception:
            continue

    return candidates


# ==============================================================================
# 3. FUNDAMENTAL & PRE-MARKET CHECK (ANTI-VALUE TRAP)
# ==============================================================================
def audit_fundamentals_and_premarket(symbol: str, current_price: float, max_chase: float, ema20: float) -> dict:
    try:
        t = yf.Ticker(symbol)
        info = t.info or {}
        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        peg_ratio = info.get("pegRatio")
        fcf = info.get("freeCashflow")
        rev_growth = info.get("revenueGrowth")
        gross_margin = info.get("grossMargins")
        target_mean = info.get("targetMeanPrice")
        pre_market = info.get("preMarketPrice")

        upside_pct = None
        if target_mean and current_price > 0:
            upside_pct = round(((float(target_mean) - current_price) / current_price) * 100, 1)

        has_positive_fcf = (fcf is not None and fcf > 0)
        rev_not_collapsing = (rev_growth is None or rev_growth >= -0.05)
        has_upside = (upside_pct is None or upside_pct >= 10.0)
        fund_pass = has_positive_fcf and rev_not_collapsing and has_upside

        premarket_note = "ตลาดยังไม่เปิด Pre-market (ใช้ราคาปิดล่าสุดอ้างอิง)"
        premarket_alert = False
        if pre_market and pre_market > 0:
            pm_val = float(pre_market)
            pm_chg = ((pm_val - current_price) / current_price) * 100
            if pm_val > max_chase:
                premarket_note = f"⚠️ Pre-market พุ่งไป ${pm_val:.2f} ({pm_chg:+.2f}%) เกินเพดานห้ามไล่ราคา (${max_chase})"
                premarket_alert = True
            elif pm_val < ema20:
                premarket_note = f"⚠️ Pre-market ย่อหลุด EMA20 ลงมาที่ ${pm_val:.2f} ({pm_chg:+.2f}%)"
                premarket_alert = True
            else:
                premarket_note = f"🟢 Pre-market เคลื่อนไหวปกติที่ ${pm_val:.2f} ({pm_chg:+.2f}%)"

        return {
            "fund_pass": fund_pass,
            "trailing_pe": round(trailing_pe, 1) if trailing_pe else "N/A",
            "forward_pe": round(forward_pe, 1) if forward_pe else "N/A",
            "peg_ratio": round(peg_ratio, 2) if peg_ratio else "N/A",
            "fcf_b": round(fcf / 1e9, 2) if fcf else 0.0,
            "rev_growth_pct": round(rev_growth * 100, 1) if rev_growth is not None else "N/A",
            "gross_margin_pct": round(gross_margin * 100, 1) if gross_margin is not None else "N/A",
            "target_mean": round(target_mean, 2) if target_mean else "N/A",
            "upside_pct": upside_pct if upside_pct is not None else 0.0,
            "premarket_note": premarket_note,
            "premarket_alert": premarket_alert
        }
    except Exception as e:
        return {
            "fund_pass": True,
            "error": str(e),
            "upside_pct": 0.0,
            "fcf_b": 0.0,
            "premarket_note": "ไม่สามารถดึงข้อมูล Pre-market ได้",
            "premarket_alert": False
        }


# ==============================================================================
# 4. NEWS & LOCAL AI CATALYST VERIFICATION
# ==============================================================================
def fetch_ticker_news(symbol: str, limit: int = 5) -> list:
    articles = []
    try:
        yf_news = yf.Ticker(symbol).news or []
        for item in yf_news[:limit]:
            content = item.get("content", item)
            title = content.get("title") or item.get("title") or ""
            summary = content.get("summary") or item.get("summary") or ""
            pub = (content.get("provider") or {}).get("displayName") or item.get("publisher") or "Yahoo Finance"
            if title:
                articles.append({"publisher": pub, "title": title, "summary": summary[:450]})
    except Exception:
        pass

    if not articles:
        try:
            rss_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:limit]:
                articles.append({
                    "publisher": "Yahoo RSS",
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", "")[:450]
                })
        except Exception:
            pass

    return articles


def verify_reversal_with_ai(stock: dict, fund: dict, news: list, ai_config: dict) -> dict:
    news_block = "\n".join([f"- [{n['publisher']}] {n['title']}: {n['summary']}" for n in news]) if news else "ไม่พบข่าวรายตัวล่าสุด"

    prompt = f"""
คุณคือนักวิเคราะห์การลงทุนสไตล์ Structural Value & Technical Reversal (ถือครอง 1-2 เดือน)
จงตรวจสอบข้อมูลของหุ้น **{stock['symbol']}** (กลุ่ม {stock['sector']}) เพื่อยืนยันว่าโครงสร้างการกลับตัวรอบ 1-2 เดือนนี้แข็งแกร่งจริงหรือไม่

[1. โครงสร้างกราฟระดับสัปดาห์]
- ราคาปิดล่าสุด: ${stock['price']} (ปรับฐานจาก High 52 สัปดาห์ {stock['drawdown_pct']}%)
- ยกฐาน Higher Low เหนือจุดต่ำสุด 45 วัน และเส้น EMA20 (${stock['ema20']}) หักหัวขึ้นแล้ว | RSI(14): {stock['rsi']}
- สัดส่วนวอลุ่มซื้อสะสม 10 วัน (Up/Down Vol Ratio): {stock['acc_vol_ratio']}x | RS vs SPY (10 วัน): {stock['rs_vs_spy']:+.2f}%

[2. ข้อมูลพื้นฐานและมูลค่า]
- Forward P/E: {fund.get('forward_pe')} | Trailing P/E: {fund.get('trailing_pe')}
  *(หมายเหตุ: หาก Trailing P/E ต่ำกว่า Forward P/E มาก มักเกิดจากกำไรพิเศษครั้งเดียวในปีที่ผ่านมา)*
- Free Cash Flow: ${fund.get('fcf_b')}B | รายได้โต (YoY): {fund.get('rev_growth_pct')}% | Gross Margin: {fund.get('gross_margin_pct')}%
- ราคาเป้าหมายเฉลี่ยนักวิเคราะห์: ${fund.get('target_mean')} (Upside: {fund.get('upside_pct')}%)

[3. ข่าวสารล่าสุด]
{news_block}

ตอบกลับเป็น JSON เท่านั้น:
{{
    "verdict": "CONFIRMED_REVERSAL",
    "drop_cause_type": "TEMPORARY_OVERREACTION",
    "has_catalyst": true,
    "has_structural_red_flag": false,
    "reasoning": "สรุปเหตุผลภาษาไทย 2-3 ประโยค ว่าราคาตกเพราะอะไร พื้นฐานยังแกร่งจริงไหม และมีปัจจัยหนุนรอบ 1-2 เดือนอย่างไร"
}}
"""
    base_url = ai_config.get("base_url", "http://localhost:11434/v1").rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {ai_config.get('api_key', 'ollama')}"
    }

    for attempt in range(2):
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": ai_config.get("model", "qwen2.5:7b"),
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 600
                },
                timeout=120
            )
            if resp.status_code == 200:
                raw = resp.json()["choices"][0]["message"]["content"]
                raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    return json.loads(match.group())
        except Exception as e:
            if attempt == 1:
                print(f"   ⚠️ AI Error ({stock['symbol']}): {e}")
            time.sleep(1.5)

    return {
        "verdict": "WATCH_ONLY",
        "drop_cause_type": "UNKNOWN",
        "has_catalyst": False,
        "has_structural_red_flag": False,
        "reasoning": "AI ไม่สามารถประมวลผลได้ทันเวลา"
    }


# ==============================================================================
# 5. SCORING ENGINE & REPORT GENERATOR
# ==============================================================================
def calculate_confidence_score(tech: dict, fund: dict, ai_res: dict) -> int:
    score = 0

    # 1. Multi-Day Accumulation & Structure (สูงสุด 35 คะแนน)
    if tech["acc_vol_ratio"] >= 1.8:
        score += 20
    elif tech["acc_vol_ratio"] >= 1.4:
        score += 15
    else:
        score += 10

    if 45 <= tech["rsi"] <= 60:
        score += 15
    else:
        score += 8

    # 2. Relative Strength & Sector (สูงสุด 15 คะแนน)
    if tech["rs_vs_spy"] >= 3.0:
        score += 10
    elif tech["rs_vs_spy"] > 0:
        score += 6

    if tech["sector_breadth"] >= 45.0:
        score += 5

    # 3. Fundamentals & Valuation (สูงสุด 25 คะแนน)
    if fund.get("fcf_b", 0) > 0:
        score += 10
    if fund.get("upside_pct", 0) >= 18.0:
        score += 10
    elif fund.get("upside_pct", 0) >= 10.0:
        score += 6
    if isinstance(fund.get("rev_growth_pct"), (int, float)) and fund["rev_growth_pct"] > 0:
        score += 5

    # 4. AI Audit (สูงสุด 25 คะแนน)
    verdict = ai_res.get("verdict", "WATCH_ONLY")
    if ai_res.get("has_structural_red_flag", False) or verdict == "REJECT_TRAP":
        return max(10, score - 40)

    if verdict == "CONFIRMED_REVERSAL":
        score += 20
    elif verdict == "WATCH_ONLY":
        score += 10

    if ai_res.get("has_catalyst", False):
        score += 5

    return min(100, score)


def export_reports(final_list: list):
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_list, f, indent=2, ensure_ascii=False)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 🔄 Structural Reversal & Limit Order Watchlist (1-2 Month Horizon)",
        f"**Generated Date (TH Time):** `{now_str}` | **Risk Capital/Trade:** `${RISK_CAPITAL:.0f}`\n",
        "## 📊 สรุปหุ้นกลับตัวเชิงโครงสร้าง (ไม่หลุดโผง่ายเมื่อพักตัว)\n",
        "| Symbol | Score | Timing Decision | Limit Buy | Max Chase | Stop Loss | Shares | TP1 | 10D AccVol |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for item in final_list:
        lines.append(
            f"| **{item['symbol']}** | **{item['score']}/100** | {item['timing_status']} | "
            f"**${item['limit_entry']}** | ${item['max_chase']} | ${item['stop_loss']} | "
            f"{item['shares']} | ${item['tp1']} | {item['acc_vol_ratio']}x |"
        )

    lines.append("\n---\n## 🔍 บทวิเคราะห์เชิงลึกรายตัว\n")

    for item in final_list:
        est_capital = round(item["limit_entry"] * item["shares"], 2)
        lines.extend([
            f"### {item['timing_status']} — {item['symbol']} ({item['sector']}) | Score: {item['score']}/100",
            f"- **คำสั่งตั้งซื้อล่วงหน้า:** `{item['order_type']}` ที่ราคา **`${item['limit_entry']}`** (ห้ามไล่เกิน `${item['max_chase']}`) | จำนวน **`{item['shares']} หุ้น`** (~`${est_capital:,.2f}`)",
            f"- **การคุมความเสี่ยง (GTC):** Stop Loss: **`${item['stop_loss']}`** (เสี่ยง `{item['risk_pct']}%`) | TP1: **`${item['tp1']}`**",
            f"- **จังหวะเข้าซื้อ:** {item['timing_reason']}",
            f"- **โครงสร้างกราฟระดับสัปดาห์:** ปิดล่าสุด `${item['price']}` (ย่อจาก High `{item['drawdown_pct']}%`), EMA20 `${item['ema20']}` (หักหัวขึ้น), RSI `{item['rsi']}`, วอลุ่มสะสม 10 วัน `{item['acc_vol_ratio']}x`, RS vs SPY (10D) `{item['rs_vs_spy']:+.2f}%`",
            f"- **พื้นฐาน & มูลค่า:** Forward P/E `{item['forward_pe']}`, Trailing P/E `{item['trailing_pe']}`, FCF `${item['fcf_b']}B`, รายได้โต `{item['rev_growth_pct']}%`, Gross Margin `{item['gross_margin_pct']}%`, เป้าเฉลี่ย `${item['target_mean']}` (`+{item['upside_pct']}%`)",
            f"- **AI Catalyst & Risk Audit (`{item['drop_cause_type']}`):** {item['ai_reasoning']}\n"
        ])

    with open(OUTPUT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================
def main():
    print("=" * 105)
    print("🔄 STRUCTURAL REVERSAL SCANNER (Multi-Week Higher Low + EMA20 Slope + 10D Accumulation)")
    print("=" * 105)

    config = load_config()
    ai_config = config.get("ai", {})
    print(f"🤖 AI Engine: {ai_config.get('model')} @ {ai_config.get('base_url')}")

    universe_df = load_sp500_universe()
    if universe_df.empty:
        return
    print(f"📋 โหลดรายชื่อหุ้น S&P 500 สำเร็จ: {len(universe_df)} บริษัท\n")

    print("📌 [STEP 1/4] กำลังดาวน์โหลดข้อมูลราคาย้อนหลัง 1 ปี (Batch Mode)...")
    price_map = download_batch_history(universe_df["Ticker"].tolist(), period="1y")

    print("\n📌 [STEP 2/4] สแกนโครงสร้างฐานกลับตัวระดับสัปดาห์ (Higher Low 45D + EMA20 Slope + 10D Accumulation)...")
    tech_candidates = scan_technical_reversals(universe_df, price_map)
    print(f"   ✅ พบหุ้นที่อยู่ในโครงสร้างกลับตัวจำนวน {len(tech_candidates)} ตัว")

    if not tech_candidates:
        print("\n⚪ ไม่พบหุ้นที่เข้าโครงสร้างกลับตัวในวันนี้")
        return

    print("\n📌 [STEP 3 & 4/4] ตรวจสอบงบการเงินและส่งให้ AI ประเมิน...")
    final_results = []

    for idx, cand in enumerate(tech_candidates, 1):
        sym = cand["symbol"]
        print(f"   [{idx}/{len(tech_candidates)}] 🔎 กำลังวิเคราะห์: {sym}...")

        fund = audit_fundamentals_and_premarket(sym, cand["price"], cand["max_chase"], cand["ema20"])
        if not fund.get("fund_pass", True):
            print("       ⛔ คัดออก (ไม่ผ่านเกณฑ์พื้นฐาน/FCF หรือ Upside ต่ำเกินไป)")
            time.sleep(0.3)
            continue

        if fund.get("premarket_alert", False):
            cand["timing_status"] = "⏳ WAIT PULLBACK (Pre-mkt Alert)"

        news = fetch_ticker_news(sym, limit=5)
        ai_res = verify_reversal_with_ai(cand, fund, news, ai_config)
        score = calculate_confidence_score(cand, fund, ai_res)

        merged = {
            **cand,
            **fund,
            "score": score,
            "drop_cause_type": ai_res.get("drop_cause_type", "UNKNOWN"),
            "ai_reasoning": ai_res.get("reasoning", "")
        }
        final_results.append(merged)
        time.sleep(0.5)

    final_results.sort(key=lambda x: x["score"], reverse=True)

    print("\n" + "=" * 105)
    print(f"{'Symbol':<7} | {'Score':<7} | {'Timing Decision':<30} | {'Limit Buy':<10} | {'Stop Loss':<10} | {'10D AccVol'}")
    print("-" * 105)
    for r in final_results:
        print(
            f"{r['symbol']:<7} | {r['score']:>3}/100 | {r['timing_status']:<30} | "
            f"${r['limit_entry']:<9} | ${r['stop_loss']:<9} | {r['acc_vol_ratio']}x"
        )
        print(f"   ├─ Timing Plan : {r['timing_reason']}")
        print(f"   └─ AI Audit    : {r['ai_reasoning']}\n")

    export_reports(final_results)
    print("=" * 105)
    print(f"✅ เสร็จสิ้น! บันทึกรายงานลงไฟล์ '{OUTPUT_MD_PATH}' เรียบร้อยแล้ว")


if __name__ == "__main__":
    main()