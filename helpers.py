"""
Helper functions for options straddle backtesting.
Extracted from fomc_tech_straddle.ipynb for reusability across sectors.
"""

import math
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from polygon import RESTClient


# =========================
# DATE HELPERS
# =========================
def get_trading_day(date_str: str, offset: int) -> str:
    """
    Weekday-only trading-day approximation (Mon–Fri).
    
    Args:
        date_str: Date string in YYYY-MM-DD format
        offset: Number of trading days to offset (positive for future, negative for past)
    
    Returns:
        Date string in YYYY-MM-DD format
    """
    current = pd.to_datetime(date_str)
    direction = 1 if offset >= 0 else -1
    days_to_move = abs(offset)

    while days_to_move > 0:
        current += timedelta(days=direction)
        if current.weekday() < 5:
            days_to_move -= 1

    return current.strftime("%Y-%m-%d")


def safe_date(s: str) -> pd.Timestamp:
    """Safe date conversion with error handling."""
    return pd.to_datetime(s, errors="coerce")


# =========================
# POLYGON DATA HELPERS
# =========================
def get_stock_close(client: RESTClient, ticker: str, date_str: str) -> float | None:
    """
    Get stock close price for a given date.
    Tries date; if missing, walks back up to 5 calendar days.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        Close price or None if not found
    """
    try:
        dt = pd.to_datetime(date_str)
        for i in range(0, 6):
            d = (dt - timedelta(days=i)).strftime("%Y-%m-%d")
            aggs = list(client.get_aggs(ticker, 1, "day", d, d))
            if aggs:
                return float(aggs[0].close)
        return None
    except Exception:
        return None


def get_stock_history_closes(client: RESTClient, ticker: str, end_date: str, lookback_days: int) -> pd.Series:
    """
    Fetches a window of closes ending at end_date.
    Uses a buffer for weekends/holidays.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        end_date: End date string in YYYY-MM-DD format
        lookback_days: Number of days to look back
    
    Returns:
        Series of close prices indexed by date
    """
    end_dt = pd.to_datetime(end_date)
    start_dt = end_dt - timedelta(days=lookback_days * 3)  # buffer
    aggs = list(client.get_aggs(
        ticker, 1, "day",
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d")
    ))
    if not aggs:
        return pd.Series(dtype=float)

    closes = pd.Series(
        [a.close for a in aggs], 
        index=[pd.to_datetime(a.timestamp, unit="ms") for a in aggs]
    )
    closes = closes.sort_index().dropna()
    return closes


def get_realized_vol_annualized(client: RESTClient, ticker: str, end_date: str, lookback_days: int = 20) -> float:
    """
    Calculate annualized realized volatility using historical closes.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        end_date: End date string in YYYY-MM-DD format
        lookback_days: Number of days for volatility calculation (default 20)
    
    Returns:
        Annualized realized volatility or NaN if insufficient data
    """
    closes = get_stock_history_closes(client, ticker, end_date, lookback_days + 2)
    if len(closes) < lookback_days + 1:
        return float("nan")

    rets = closes.pct_change().dropna()
    if len(rets) < lookback_days:
        return float("nan")

    daily_vol = float(rets.tail(lookback_days).std(ddof=1))
    return daily_vol * math.sqrt(252.0)


def get_options_contracts_historical(client: RESTClient, ticker: str, trade_date: str, 
                                     min_dte: int = 10, max_dte: int = 60):
    """
    Fetch historical options contracts for a given ticker and trade date.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        trade_date: Trade date string in YYYY-MM-DD format
        min_dte: Minimum days to expiration
        max_dte: Maximum days to expiration
    
    Returns:
        List of options contracts
    """
    trade_dt = pd.to_datetime(trade_date)
    exp_min = (trade_dt + timedelta(days=min_dte)).strftime("%Y-%m-%d")
    exp_max = (trade_dt + timedelta(days=max_dte)).strftime("%Y-%m-%d")

    try:
        contracts = list(client.list_options_contracts(
            underlying_ticker=ticker,
            expiration_date_gte=exp_min,
            expiration_date_lte=exp_max,
            expired=True,
            limit=1000
        ))
        return contracts
    except Exception:
        return []


def get_option_close(client: RESTClient, option_ticker: str, date_str: str) -> float | None:
    """
    Get option close price for a given date.
    
    Args:
        client: Polygon REST client
        option_ticker: Option contract ticker
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        Close price or None if not found
    """
    try:
        d = pd.to_datetime(date_str).strftime("%Y-%m-%d")
        aggs = list(client.get_aggs(option_ticker, 1, "day", d, d))
        if aggs:
            return float(aggs[0].close)
        return None
    except Exception:
        return None


# =========================
# BLACK–SCHOLES + IV SOLVER
# =========================
def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """
    Black-Scholes option pricing formula.
    
    Args:
        S: Spot price
        K: Strike price
        T: Time to expiration (years)
        r: Risk-free rate (annual)
        sigma: Volatility (annual)
        option_type: "call" or "put"
    
    Returns:
        Option price or NaN if invalid inputs
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return float("nan")

    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def implied_vol_bisect(price: float, S: float, K: float, T: float, r: float, option_type: str,
                       lo: float = 1e-6, hi: float = 5.0, tol: float = 1e-6, max_iter: int = 120) -> float:
    """
    Robust bisection IV solver.
    
    Args:
        price: Market option price
        S: Spot price
        K: Strike price
        T: Time to expiration (years)
        r: Risk-free rate (annual)
        option_type: "call" or "put"
        lo: Lower bound for bisection
        hi: Upper bound for bisection
        tol: Convergence tolerance
        max_iter: Maximum iterations
    
    Returns:
        Implied volatility or NaN if no solution found
    """
    if price is None or np.isnan(price) or price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return float("nan")

    discK = K * math.exp(-r * T)
    if option_type == "call":
        intrinsic = max(0.0, S - discK)
    else:
        intrinsic = max(0.0, discK - S)
    if price < intrinsic:
        return float("nan")

    f_lo = bs_price(S, K, T, r, lo, option_type) - price
    f_hi = bs_price(S, K, T, r, hi, option_type) - price

    if np.isnan(f_lo) or np.isnan(f_hi) or (f_lo * f_hi > 0):
        return float("nan")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = bs_price(S, K, T, r, mid, option_type) - price
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid <= 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid

    return 0.5 * (lo + hi)


# =========================
# STRADDLE SELECTION
# =========================
def select_paper_aligned_straddle(
    client: RESTClient,
    ticker: str,
    trade_date: str,
    spot_price: float,
    min_dte: int = 10,
    max_dte: int = 60,
    min_option_price: float = 0.125,
    min_moneyness: float = 0.9,
    max_moneyness: float = 1.1,
) -> tuple[dict | None, dict | None, dict]:
    """
    Select ATM straddle following paper-aligned methodology.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        trade_date: Trade date string in YYYY-MM-DD format
        spot_price: Current stock price
        min_dte: Minimum days to expiration
        max_dte: Maximum days to expiration
        min_option_price: Minimum option price filter
        min_moneyness: Minimum moneyness (S/K) filter
        max_moneyness: Maximum moneyness (S/K) filter
    
    Returns:
        Tuple of (call_dict, put_dict, info_dict)
    """
    contracts = get_options_contracts_historical(client, ticker, trade_date, min_dte, max_dte)
    if not contracts:
        return None, None, {"skip_reason": "no_contracts"}

    df = pd.DataFrame([{
        "ticker": c.ticker,
        "strike": float(c.strike_price),
        "expiry": str(c.expiration_date),
        "type": str(c.contract_type)
    } for c in contracts])

    if df.empty:
        return None, None, {"skip_reason": "empty_contract_df"}

    df["moneyness"] = spot_price / df["strike"]
    df = df[(df["moneyness"] >= min_moneyness) & (df["moneyness"] <= max_moneyness)]
    if df.empty:
        return None, None, {"skip_reason": "no_near_atm"}

    # Iterate expiries and strikes (first found that meets liquidity/price rules)
    for expiry in sorted(df["expiry"].unique()):
        exp_df = df[df["expiry"] == expiry]

        for strike in sorted(exp_df["strike"].unique()):
            call_row = exp_df[(exp_df["strike"] == strike) & (exp_df["type"] == "call")]
            put_row  = exp_df[(exp_df["strike"] == strike) & (exp_df["type"] == "put")]

            if call_row.empty or put_row.empty:
                continue

            call_tkr = call_row.iloc[0]["ticker"]
            put_tkr  = put_row.iloc[0]["ticker"]

            call_px = get_option_close(client, call_tkr, trade_date)
            put_px  = get_option_close(client, put_tkr, trade_date)
            if call_px is None or put_px is None:
                continue
            if call_px < min_option_price or put_px < min_option_price:
                continue

            dte_days = (pd.to_datetime(expiry) - pd.to_datetime(trade_date)).days

            call = {"ticker": call_tkr, "price": call_px, "strike": strike, "expiry": expiry}
            put  = {"ticker": put_tkr,  "price": put_px}

            info = {
                "moneyness": spot_price / strike,
                "dte": dte_days,
                "straddle_cost": call_px + put_px,
                "skip_reason": ""
            }
            return call, put, info

    return None, None, {"skip_reason": "no_pair_passed_filters"}


def select_straddle_with_iv_filter(
    client: RESTClient,
    ticker: str,
    trade_date: str,
    spot_price: float,
    min_dte: int = 10,
    max_dte: int = 60,
    min_option_price: float = 0.125,
    min_moneyness: float = 0.9,
    max_moneyness: float = 1.1,
    r_annual: float = 0.05,
    rv_lookback_days: int = 20,
    max_iv_rv: float = 1.75,
    max_abs_atm_iv: float = 0.90,
    min_abs_atm_iv: float = 0.08,
) -> tuple[dict | None, dict | None, dict]:
    """
    Select ATM straddle with IV regime filter.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        trade_date: Trade date string in YYYY-MM-DD format
        spot_price: Current stock price
        min_dte: Minimum days to expiration
        max_dte: Maximum days to expiration
        min_option_price: Minimum option price filter
        min_moneyness: Minimum moneyness (S/K) filter
        max_moneyness: Maximum moneyness (S/K) filter
        r_annual: Annual risk-free rate
        rv_lookback_days: Days to look back for realized volatility
        max_iv_rv: Maximum IV/RV ratio (skip if exceeded)
        max_abs_atm_iv: Maximum absolute ATM IV
        min_abs_atm_iv: Minimum absolute ATM IV
    
    Returns:
        Tuple of (call_dict, put_dict, info_dict)
    """
    contracts = get_options_contracts_historical(client, ticker, trade_date, min_dte, max_dte)
    if not contracts:
        return None, None, {"skip_reason": "no_contracts"}

    df = pd.DataFrame([{
        "ticker": c.ticker,
        "strike": float(c.strike_price),
        "expiry": str(c.expiration_date),
        "type": str(c.contract_type)
    } for c in contracts])

    if df.empty:
        return None, None, {"skip_reason": "empty_contract_df"}

    df["moneyness"] = spot_price / df["strike"]
    df = df[(df["moneyness"] >= min_moneyness) & (df["moneyness"] <= max_moneyness)]
    if df.empty:
        return None, None, {"skip_reason": "no_near_atm"}

    # Pre-compute realized vol for IV/RV filter
    rv20 = get_realized_vol_annualized(client, ticker, trade_date, lookback_days=rv_lookback_days)

    # Iterate expiries and strikes
    for expiry in sorted(df["expiry"].unique()):
        exp_df = df[df["expiry"] == expiry]

        for strike in sorted(exp_df["strike"].unique()):
            call_row = exp_df[(exp_df["strike"] == strike) & (exp_df["type"] == "call")]
            put_row  = exp_df[(exp_df["strike"] == strike) & (exp_df["type"] == "put")]

            if call_row.empty or put_row.empty:
                continue

            call_tkr = call_row.iloc[0]["ticker"]
            put_tkr  = put_row.iloc[0]["ticker"]

            call_px = get_option_close(client, call_tkr, trade_date)
            put_px  = get_option_close(client, put_tkr, trade_date)
            if call_px is None or put_px is None:
                continue
            if call_px < min_option_price or put_px < min_option_price:
                continue

            dte_days = (pd.to_datetime(expiry) - pd.to_datetime(trade_date)).days
            T = max(dte_days / 365.25, 1e-6)

            call_iv = implied_vol_bisect(call_px, spot_price, strike, T, r_annual, "call")
            put_iv  = implied_vol_bisect(put_px,  spot_price, strike, T, r_annual, "put")
            straddle_iv = float(np.nanmean([call_iv, put_iv]))

            if np.isnan(straddle_iv):
                continue

            # Absolute IV guardrails
            if min_abs_atm_iv is not None and straddle_iv < min_abs_atm_iv:
                continue
            if max_abs_atm_iv is not None and straddle_iv > max_abs_atm_iv:
                continue

            # IV/RV regime filter (primary)
            iv_rv = float("nan")
            if (not np.isnan(rv20)) and rv20 > 0:
                iv_rv = straddle_iv / rv20
                if iv_rv > max_iv_rv:
                    continue
            else:
                # Skip if RV can't be computed
                continue

            # Passed regime filter
            call = {"ticker": call_tkr, "price": call_px, "strike": strike, "expiry": expiry}
            put  = {"ticker": put_tkr,  "price": put_px}

            info = {
                "moneyness": spot_price / strike,
                "dte": dte_days,
                "straddle_cost": call_px + put_px,
                "atm_iv": straddle_iv,
                "rv20": float(rv20),
                "iv_rv": float(iv_rv),
                "skip_reason": ""
            }
            return call, put, info

    return None, None, {"skip_reason": "no_pair_passed_filters"}


# =========================
# METRICS
# =========================
def portfolio_metrics(df: pd.DataFrame, annual_rf_rate: float = 0.05) -> dict:
    """
    Calculate portfolio performance metrics.
    
    Args:
        df: DataFrame with backtest results
        annual_rf_rate: Annual risk-free rate for Sharpe/Sortino calculation
    
    Returns:
        Dictionary of performance metrics
    """
    df = df.copy()
    df = df[df["skipped"] == False].copy()
    if df.empty:
        return {"error": "No executed trades (all skipped or none found)."}

    r = df["straddle_return"].astype(float)

    start = pd.to_datetime(df["event_date"].min())
    end = pd.to_datetime(df["event_date"].max())
    years = max((end - start).days / 365.25, 1e-9)

    num_trades = len(df)
    trades_per_year = num_trades / years

    rf_per_trade = (1 + annual_rf_rate) ** (1 / trades_per_year) - 1
    excess = r - rf_per_trade

    std = float(r.std(ddof=1))
    sharpe = float(excess.mean() / std * math.sqrt(trades_per_year)) if std > 0 else float("nan")

    downside = excess[excess < 0]
    dd_std = float(downside.std(ddof=1)) if len(downside) > 1 else float("nan")
    sortino = float(excess.mean() / dd_std * math.sqrt(trades_per_year)) if dd_std and dd_std > 0 else float("nan")

    win_rate = float((r > 0).mean())

    equity = df.sort_values("event_date").copy()
    equity["cum_pnl"] = equity["pnl_dollars"].cumsum()
    equity["peak"] = equity["cum_pnl"].cummax()
    equity["dd"] = equity["cum_pnl"] - equity["peak"]
    max_dd = float(equity["dd"].min())

    total_return = float(df["pnl_dollars"].sum() / df["capital_invested"].sum())
    cagr = (1 + total_return) ** (1 / years) - 1

    gross_profit = float(df.loc[df["pnl_dollars"] > 0, "pnl_dollars"].sum())
    gross_loss = float(abs(df.loc[df["pnl_dollars"] < 0, "pnl_dollars"].sum()))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    return {
        "Trades": int(num_trades),
        "Trades_per_Year": round(trades_per_year, 2),
        "Sharpe_RFadj": round(sharpe, 3),
        "Sortino_RFadj": round(sortino, 3),
        "CAGR_%": round(cagr * 100, 2),
        "Win_Rate_%": round(win_rate * 100, 2),
        "Profit_Factor": round(profit_factor, 3),
        "Max_Drawdown_$": round(max_dd, 2),
        "RF_per_Trade_%": round(rf_per_trade * 100, 4),
    }


# =========================
# BACKTEST RUNNER
# =========================
def run_single_ticker_backtest(
    client: RESTClient,
    ticker: str,
    earnings_dates: list[str],
    fomc_dates: list[str],
    entry_days_before: int = 3,
    exit_days_after: int = 0,
    use_iv_filter: bool = False,
    min_dte: int = 10,
    max_dte: int = 60,
    min_option_price: float = 0.125,
    min_moneyness: float = 0.9,
    max_moneyness: float = 1.1,
    r_annual: float = 0.05,
    rv_lookback_days: int = 20,
    max_iv_rv: float = 1.75,
    max_abs_atm_iv: float = 0.90,
    min_abs_atm_iv: float = 0.08,
    sleep_seconds: float = 0.35,
) -> list[dict]:
    """
    Run backtest for a single ticker with FOMC and earnings events.
    
    Args:
        client: Polygon REST client
        ticker: Stock ticker symbol
        earnings_dates: List of earnings dates for this ticker
        fomc_dates: List of FOMC announcement dates
        entry_days_before: Days before event to enter trade
        exit_days_after: Days after event to exit trade
        use_iv_filter: Whether to apply IV regime filter
        min_dte: Minimum days to expiration
        max_dte: Maximum days to expiration
        min_option_price: Minimum option price filter
        min_moneyness: Minimum moneyness (S/K) filter
        max_moneyness: Maximum moneyness (S/K) filter
        r_annual: Annual risk-free rate
        rv_lookback_days: Days to look back for realized volatility
        max_iv_rv: Maximum IV/RV ratio (skip if exceeded)
        max_abs_atm_iv: Maximum absolute ATM IV
        min_abs_atm_iv: Minimum absolute ATM IV
        sleep_seconds: Seconds to sleep between API calls
    
    Returns:
        List of trade result dictionaries
    """
    results = []
    
    # Combine FOMC and earnings events
    event_list = [(d, "FOMC") for d in fomc_dates]
    event_list += [(d, "EARNINGS") for d in earnings_dates]
    event_list = sorted(event_list, key=lambda x: x[0])
    
    for event_date, event_type in event_list:
        event_dt = safe_date(event_date)
        if pd.isna(event_dt):
            continue
        if event_dt > pd.Timestamp(datetime.now()):
            continue
        
        entry_date = get_trading_day(event_date, -entry_days_before)
        exit_date = get_trading_day(event_date, exit_days_after)
        
        spot_entry = get_stock_close(client, ticker, entry_date)
        if spot_entry is None:
            continue
        
        # Select straddle (with or without IV filter)
        if use_iv_filter:
            call, put, info = select_straddle_with_iv_filter(
                client, ticker, entry_date, spot_entry,
                min_dte=min_dte, max_dte=max_dte,
                min_option_price=min_option_price,
                min_moneyness=min_moneyness, max_moneyness=max_moneyness,
                r_annual=r_annual, rv_lookback_days=rv_lookback_days,
                max_iv_rv=max_iv_rv, max_abs_atm_iv=max_abs_atm_iv,
                min_abs_atm_iv=min_abs_atm_iv
            )
        else:
            call, put, info = select_paper_aligned_straddle(
                client, ticker, entry_date, spot_entry,
                min_dte=min_dte, max_dte=max_dte,
                min_option_price=min_option_price,
                min_moneyness=min_moneyness, max_moneyness=max_moneyness
            )
        
        if call is None or put is None:
            # Record skipped trade
            results.append({
                "ticker": ticker,
                "event_date": event_date,
                "event_type": event_type,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "skipped": True,
                "skip_reason": info.get("skip_reason", "")
            })
            time.sleep(sleep_seconds)
            continue
        
        # Get exit prices
        call_exit = get_option_close(client, call["ticker"], exit_date)
        put_exit = get_option_close(client, put["ticker"], exit_date)
        if call_exit is None or put_exit is None:
            time.sleep(sleep_seconds)
            continue
        
        # Calculate returns
        entry_cost = call["price"] + put["price"]
        exit_value = call_exit + put_exit
        straddle_return = (exit_value - entry_cost) / entry_cost
        
        # Build result record
        result = {
            "ticker": ticker,
            "event_date": event_date,
            "event_type": event_type,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "skipped": False,
            "skip_reason": "",
            "dte": info["dte"],
            "moneyness": info["moneyness"],
            "entry_cost": entry_cost,
            "exit_value": exit_value,
            "straddle_return": straddle_return,
        }
        
        # Add IV metrics if using IV filter
        if use_iv_filter:
            result.update({
                "atm_iv": info.get("atm_iv"),
                "rv20": info.get("rv20"),
                "iv_rv": info.get("iv_rv")
            })
        
        results.append(result)
        time.sleep(sleep_seconds)
    
    return results
