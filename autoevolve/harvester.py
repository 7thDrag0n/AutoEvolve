"""
autoevolve/harvester.py
=======================
Reads FreqTrade's SQLite database and produces performance snapshots
for the orchestrator and for the LLM context.

Database facts (verified against actual FT 2024+ schema):
  close_profit        FLOAT   — profit ratio (decimal, e.g. 0.0054 = 0.54%)
  close_profit_abs    FLOAT   — profit in stake currency (USDT)
  realized_profit     FLOAT   — same as close_profit_abs for fully-closed trades;
                                tracks running profit including partial exits
  is_short            BOOLEAN — 1 for short, 0 for long
  leverage            FLOAT   — leverage multiplier (1.0 = no leverage)
  enter_tag           VARCHAR — entry signal label from strategy
  exit_reason         VARCHAR — why trade was closed
  funding_fees        FLOAT   — cumulative funding fees paid/received (futures)
  open_trade_value    FLOAT   — notional USDT value at open
  max_rate / min_rate FLOAT   — high/low price during trade lifetime
  stop_loss_pct       FLOAT   — current stop loss % (negative, e.g. -0.011)
  initial_stop_loss_pct FLOAT — initial stop loss %
  is_stop_loss_trailing BOOLEAN
  trading_mode        VARCHAR — 'FUTURES' or 'SPOT'
  open_date / close_date DATETIME — used to compute trade_duration_min

NOTE: there is NO profit_ratio or profit_abs column in modern FT.
      Old FT schemas (pre-2022) used those names — we handle both.
"""

from __future__ import annotations

import logging
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .utils import cfg, append_log, as_utc, read_ft_config

logger = logging.getLogger("autoevolve.harvester")


# ── Schema version detection ──────────────────────────────────────────────────

def _detect_schema(col_names: set) -> dict:
    """
    Return SQL expressions aliased to canonical names,
    based on which columns are present.
    Returns dict: canonical_name -> sql_expression
    """
    exprs = {}

    # ── profit ratio ──────────────────────────────────────────────
    # Modern FT (2022+): close_profit
    # Old FT (pre-2022): profit_ratio
    if "close_profit" in col_names:
        exprs["profit_ratio"] = "close_profit"
    elif "profit_ratio" in col_names:
        exprs["profit_ratio"] = "profit_ratio"
    elif "realized_profit" in col_names and "stake_amount" in col_names:
        # last resort: derive ratio from abs / stake
        exprs["profit_ratio"] = (
            "CASE WHEN stake_amount > 0 "
            "THEN realized_profit / stake_amount ELSE 0.0 END"
        )
    else:
        exprs["profit_ratio"] = "0.0"

    # ── profit absolute (stake currency) ─────────────────────────
    # Modern FT: close_profit_abs  (= realized_profit for fully closed)
    if "close_profit_abs" in col_names:
        exprs["profit_abs"] = "close_profit_abs"
    elif "profit_abs" in col_names:
        exprs["profit_abs"] = "profit_abs"
    elif "realized_profit" in col_names:
        exprs["profit_abs"] = "realized_profit"
    else:
        exprs["profit_abs"] = "0.0"

    # ── funding fees (futures only) ───────────────────────────────
    if "funding_fees" in col_names:
        exprs["funding_fees"] = "COALESCE(funding_fees, 0.0)"
    else:
        exprs["funding_fees"] = "0.0"

    # ── trade direction ───────────────────────────────────────────
    if "is_short" in col_names:
        exprs["is_short"] = "COALESCE(is_short, 0)"
    else:
        exprs["is_short"] = "0"

    # ── leverage ──────────────────────────────────────────────────
    if "leverage" in col_names:
        exprs["leverage"] = "COALESCE(leverage, 1.0)"
    else:
        exprs["leverage"] = "1.0"

    # ── entry / exit labels ───────────────────────────────────────
    exprs["enter_tag"]   = "COALESCE(enter_tag, '')"   if "enter_tag"   in col_names else "''"
    exprs["exit_reason"] = "COALESCE(exit_reason, '')" if "exit_reason" in col_names else "''"

    # ── stop loss ─────────────────────────────────────────────────
    exprs["stop_loss_pct"]         = "COALESCE(stop_loss_pct, 0.0)"         if "stop_loss_pct"         in col_names else "0.0"
    exprs["initial_stop_loss_pct"] = "COALESCE(initial_stop_loss_pct, 0.0)" if "initial_stop_loss_pct" in col_names else "0.0"
    exprs["is_stop_loss_trailing"] = "COALESCE(is_stop_loss_trailing, 0)"   if "is_stop_loss_trailing" in col_names else "0"

    # ── price extremes during trade ───────────────────────────────
    exprs["max_rate"] = "COALESCE(max_rate, close_rate, 0.0)" if "max_rate" in col_names else "0.0"
    exprs["min_rate"] = "COALESCE(min_rate, close_rate, 0.0)" if "min_rate" in col_names else "0.0"

    # ── notional value ────────────────────────────────────────────
    exprs["open_trade_value"] = "COALESCE(open_trade_value, stake_amount)" if "open_trade_value" in col_names else "stake_amount"

    return exprs


# ── SQL builder ───────────────────────────────────────────────────────────────

def _build_sql(col_names: set, where: str = "") -> str:
    """Build SELECT with only columns that exist, using canonical aliases."""
    exprs = _detect_schema(col_names)

    # Always-present columns (all NOT NULL in FT schema)
    parts = [
        "id",
        "pair",
        "is_open",
        "open_rate",
        "COALESCE(close_rate, 0.0) AS close_rate",
        "stake_amount",
        "amount",
        "open_date",
        "COALESCE(close_date, '') AS close_date",
        f"{exprs['profit_ratio']}     AS profit_ratio",
        f"{exprs['profit_abs']}       AS profit_abs",
        f"{exprs['is_short']}         AS is_short",
        f"{exprs['leverage']}         AS leverage",
        f"{exprs['enter_tag']}        AS enter_tag",
        f"{exprs['exit_reason']}      AS exit_reason",
        f"{exprs['funding_fees']}     AS funding_fees",
        f"{exprs['stop_loss_pct']}    AS stop_loss_pct",
        f"{exprs['initial_stop_loss_pct']} AS initial_stop_loss_pct",
        f"{exprs['is_stop_loss_trailing']} AS is_stop_loss_trailing",
        f"{exprs['max_rate']}         AS max_rate",
        f"{exprs['min_rate']}         AS min_rate",
        f"{exprs['open_trade_value']} AS open_trade_value",
    ]
    # Optional but useful
    for col in ("trading_mode", "base_currency", "stake_currency", "strategy", "timeframe"):
        if col in col_names:
            parts.append(f"COALESCE({col}, '') AS {col}")

    where_clause = f"WHERE {where}" if where else ""
    return f"SELECT {', '.join(parts)} FROM trades {where_clause} ORDER BY COALESCE(close_date, open_date) ASC, id ASC"


# ── Core loader ───────────────────────────────────────────────────────────────

class Harvester:

    def __init__(self):
        self._waiting_db_path: Optional[Path] = None

    def _open_db(self) -> Optional[tuple]:
        """
        Open the SQLite DB. Returns (conn, col_names set) or None on failure.
        Uses WAL mode for safe reads while FT is writing.
        """
        raw = cfg("freqtrade", "db_path", default="")
        if not raw:
            append_log("WARNING", "harvester: db_path not set in config.yaml")
            return None

        p = Path(raw).expanduser().resolve()
        if not p.exists():
            if self._waiting_db_path != p:
                append_log("INFO", f"harvester: waiting for configured database: {p}")
                self._waiting_db_path = p
            return None

        conn = None
        try:
            # Read-only mode also prevents creating an empty DB if FT removes it
            # between the existence check and this connection (e.g. during reset).
            conn = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True,
                                   check_same_thread=False, timeout=10)

            cols_info = conn.execute("PRAGMA table_info(trades)").fetchall()
            col_names = {row[1] for row in cols_info}
            if not col_names:
                conn.close()
                append_log("WARNING", f"harvester: trades table empty or missing in {p}")
                return None
            if self._waiting_db_path is not None:
                append_log("INFO", f"harvester: configured database available — reading {p}")
                self._waiting_db_path = None
            return conn, col_names
        except Exception as e:
            if conn is not None:
                conn.close()
            append_log("ERROR", f"harvester: cannot open DB {p}: {e}")
            return None

    def _load(self, where: str = "", params: tuple = ()) -> pd.DataFrame:
        """Load trades from DB into a typed DataFrame."""
        result = self._open_db()
        if result is None:
            return pd.DataFrame()
        conn, col_names = result
        try:
            if "strategy" in col_names:
                where = f"({where}) AND strategy = ?" if where else "strategy = ?"
                params = (*params, cfg("freqtrade", "strategy_name", default="AutoEvolveStrategy"))
            sql = _build_sql(col_names, where)
            df  = pd.read_sql_query(sql, conn, params=params)
        except Exception as e:
            append_log("ERROR", f"harvester: query error: {e}")
            df = pd.DataFrame()
        finally:
            conn.close()

        if df.empty:
            return df

        # ── Type enforcement ────────────────────────────────────────
        float_cols = ["profit_ratio", "profit_abs", "leverage", "funding_fees",
                      "open_rate", "close_rate", "stake_amount", "amount",
                      "stop_loss_pct", "initial_stop_loss_pct",
                      "max_rate", "min_rate", "open_trade_value"]
        for c in float_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        bool_cols = ["is_open", "is_short", "is_stop_loss_trailing"]
        for c in bool_cols:
            if c in df.columns:
                df[c] = df[c].fillna(0).astype(int)

        str_cols = ["pair", "enter_tag", "exit_reason"]
        for c in str_cols:
            if c in df.columns:
                df[c] = df[c].fillna("").astype(str)

        # ── Derived columns ─────────────────────────────────────────
        # trade_duration_min: computed from open/close dates
        if "open_date" in df.columns and "close_date" in df.columns:
            try:
                od = pd.to_datetime(df["open_date"], errors="coerce", utc=True, format="mixed")
                cd = pd.to_datetime(df["close_date"], errors="coerce", utc=True, format="mixed")
                df["trade_duration_min"] = ((cd - od)
                    .dt.total_seconds()
                    .div(60)
                    .fillna(0)
                    .clip(lower=0)
                    .round(1))
            except Exception:
                df["trade_duration_min"] = 0.0

        return df

    # ── Public API ────────────────────────────────────────────────────────────

    def snapshot(self, since: Optional[str] = None, open_profits: Optional[list] = None) -> dict:
        """Full performance snapshot: closed trades + open count."""
        df = self._load()
        if df.empty:
            return self._empty_snapshot()

        capital = self._initial_capital()
        carryover_closed_pnl = 0.0
        carryover_open = 0
        if since:
            cutoff = pd.Timestamp(as_utc(since))
            closes = pd.to_datetime(df["close_date"], utc=True, errors="coerce", format="mixed")
            if capital is not None:
                capital += float(df.loc[(df["is_open"] == 0) & (closes <= cutoff), "profit_abs"].sum())
            # Evaluate outcomes closed after deployment, including existing positions.
            opens = pd.to_datetime(df["open_date"], utc=True, errors="coerce", format="mixed")
            carryover_open = int(((opens < cutoff) & (df["is_open"] == 1)).sum())
            carryover_closed_pnl = float(df.loc[(opens < cutoff) & (closes > cutoff) & (df["is_open"] == 0), "profit_abs"].sum())
            df = df[(closes > cutoff) | (df["is_open"] == 1)].copy()
            if df.empty:
                empty = self._empty_snapshot()
                empty["evaluation_since"] = since
                return empty
        closed = df[df["is_open"] == 0].copy()
        open_  = df[df["is_open"] == 1]

        # Most recent trade entry time (open or closed) — used by idle trigger
        # to detect when the strategy last opened a position
        last_entry_date = ""
        if "open_date" in df.columns and not df.empty:
            try:
                last_entry_date = as_utc(str(df["open_date"].max())).isoformat()
            except Exception:
                pass

        by_id = {p["id"]: p for p in open_profits or [] if p.get("id") is not None}
        by_pair = {p["pair"]: p for p in open_profits or []}

        # Recent trades (last 20 closed) for LLM context
        # All trades (closed + open) sorted by open_date ascending — LLM gets
        # the last trade_history_count of these, sliced in improver.py.
        # No cap here; improver controls the final count.
        all_trades_sorted = df.sort_values("open_date", ascending=True)
        recent = []
        for _, r in all_trades_sorted.iterrows():
            from datetime import datetime as _dt, timezone as _tz
            is_open = bool(r.get("is_open", 0))
            open_dt = str(r.get("open_date", ""))
            try:
                open_dt_fmt = _dt.fromisoformat(open_dt[:19]).strftime("%b %d %H:%M")
            except Exception:
                open_dt_fmt = open_dt[:16]

            if is_open:
                # Duration so far for open trades
                try:
                    od = _dt.fromisoformat(open_dt[:19]).replace(tzinfo=_tz.utc)
                    dur_min = round((_dt.now(_tz.utc) - od).total_seconds() / 60, 1)
                except Exception:
                    dur_min = 0.0
                close_dt_fmt = None
                profit_pct   = None   # not known yet for open trades
                profit_abs   = None
                exit_reason  = None
            else:
                close_dt = str(r.get("close_date", ""))
                try:
                    close_dt_fmt = _dt.fromisoformat(close_dt[:19]).strftime("%b %d %H:%M")
                except Exception:
                    close_dt_fmt = close_dt[:16]
                dur_min     = round(float(r.get("trade_duration_min", 0)), 1)
                profit_pct  = round(float(r.get("profit_ratio", 0)) * 100, 3)
                profit_abs  = round(float(r.get("profit_abs", 0)), 4)
                exit_reason = str(r.get("exit_reason", ""))

            recent.append({
                "id":           int(r["id"]),
                "pair":         r.get("pair", ""),
                "open":         is_open,
                "is_short":     bool(r.get("is_short", 0)),
                "leverage":     round(float(r.get("leverage") or 1.0), 1),
                "profit_pct":   profit_pct,
                "profit_abs":   profit_abs,
                "funding_fees": round(float(r.get("funding_fees", 0)), 4),
                "enter_tag":    str(r.get("enter_tag", "")),
                "exit_reason":  exit_reason,
                "duration_min": dur_min,
                "stop_loss_pct":round(float(r.get("stop_loss_pct", 0)) * 100, 2),
                "open_date":    open_dt_fmt,
                "close_date":   close_dt_fmt,
                "open_date_utc": as_utc(open_dt).isoformat(),
                "close_date_utc": as_utc(str(r["close_date"])).isoformat() if not is_open else None,
            })

        # Open trade details for dashboard
        open_list = []
        for _, r in open_.iterrows():
            open_dt = str(r.get("open_date", ""))
            try:
                from datetime import datetime as _dt, timezone as _tz
                open_dt_fmt = _dt.fromisoformat(open_dt[:19]).strftime("%b %d %H:%M")
                # Duration so far
                od = _dt.fromisoformat(open_dt[:19]).replace(tzinfo=_tz.utc)
                dur_min = round(((_dt.now(_tz.utc) - od).total_seconds()) / 60, 1)
            except Exception:
                open_dt_fmt = open_dt[:16]
                dur_min = 0.0

            open_list.append({
                "id":         int(r["id"]),
                "pair":       r.get("pair", ""),
                "is_short":   bool(r.get("is_short", 0)),
                "leverage":   round(float(r.get("leverage") or 1.0), 1),
                "open_rate":  round(float(r.get("open_rate", 0)), 6),
                "stake":      round(float(r.get("stake_amount", 0)), 2),
                "enter_tag":  str(r.get("enter_tag", "")),
                "open_date":  open_dt_fmt,
                "duration_min": dur_min,
            })

        for trade in open_list:
            live = by_id.get(trade["id"])
            if live is None and not by_id:
                live = by_pair.get(trade["pair"])
            trade["profit_pct"] = live.get("profit_pct") if live else None
            trade["profit_abs"] = live.get("profit_abs") if live else None
        available = all(trade["profit_abs"] is not None for trade in open_list)
        open_pnl = round(sum(trade["profit_abs"] for trade in open_list), 4) if available else None
        open_by_id = {trade["id"]: trade for trade in open_list}
        for trade in recent:
            if trade["open"]:
                live = open_by_id[trade["id"]]
                trade["profit_pct"] = live["profit_pct"]
                trade["profit_abs"] = live["profit_abs"]
        metrics = self._compute_metrics(closed, capital, live_open_pnl=open_pnl,
                                        window_start=as_utc(since) if since else None)

        return {
            "total_closed": int(len(closed)),
            "total_open":   int(len(open_)),
            "consecutive_losses": self._consecutive_losses(closed),
            "last_entry_date":    last_entry_date,
            "metrics":      metrics,
            "recent":       recent,
            "open_list":    open_list,
            "evaluation_since": since,
            "carryover_open": carryover_open,
            "carryover_closed_pnl": round(carryover_closed_pnl, 4),
            "open_profit_available": available,
            "open_pnl": open_pnl,
        }

    def trades_since(self, since_dt_str: str) -> dict:
        """Trades closed after the UTC deployment cutoff, including existing positions."""
        if not since_dt_str:
            return self.snapshot()
        snap = self.snapshot(since=since_dt_str)
        return {"count": snap["total_closed"], "metrics": snap["metrics"]}

    def open_trade_count(self) -> int:
        """Fast count of currently open trades."""
        result = self._open_db()
        if result is None:
            return 0
        conn, _ = result
        try:
            query = "SELECT COUNT(*) FROM trades WHERE is_open = 1"
            columns = {row[1] for row in conn.execute("PRAGMA table_info(trades)")}
            params = ()
            if "strategy" in columns:
                query += " AND strategy = ?"
                params = (cfg("freqtrade", "strategy_name", default="AutoEvolveStrategy"),)
            n = conn.execute(query, params).fetchone()[0]
        except Exception:
            n = 0
        finally:
            conn.close()
        return int(n)

    # ── Metrics engine ────────────────────────────────────────────────────────

    def _initial_capital(self) -> Optional[float]:
        """Capital at the start of the retained DB history, in stake currency."""
        explicit = cfg("freqtrade", "initial_capital", default=None)
        if explicit is not None:
            return float(explicit) if float(explicit) > 0 else None
        try:
            config = read_ft_config()
            capital = config.get("available_capital")
            if capital is None and config.get("dry_run", False):
                capital = config.get("dry_run_wallet", 1000)
                if isinstance(capital, dict):
                    capital = capital.get(config.get("stake_currency", "USDT"))
            return float(capital) if capital is not None and float(capital) > 0 else None
        except (OSError, ValueError, TypeError) as exc:
            append_log("WARNING", f"harvester: initial capital unavailable: {exc}")
            return None

    def _compute_metrics(self, df: pd.DataFrame, initial_capital: Optional[float] = None,
                         live_open_pnl: Optional[float] = 0.0,
                         as_of: Optional[datetime] = None,
                         window_start: Optional[datetime] = None) -> dict:
        """Compute all strategy performance metrics from a closed-trades DataFrame."""
        if df.empty:
            return {}

        df = df.sort_values(["close_date", "id"], kind="stable")
        p   = df["profit_ratio"].astype(float).values
        abs_  = df["profit_abs"].astype(float).values

        wins  = p[p >  0]
        loss  = p[p < 0]
        n     = len(p)

        # ── Core metrics ──────────────────────────────────────────
        win_rate      = round(len(wins) / n, 4) if n else 0.0
        gross_profit  = float(abs_[abs_ > 0].sum())
        gross_loss    = float(-abs_[abs_ < 0].sum())
        profit_factor = round(gross_profit / gross_loss, 4) if gross_loss > 0 else None

        # ── Risk-adjusted metrics ─────────────────────────────────
        cum_pnl = np.r_[0.0, np.cumsum(abs_)]
        mdd = None
        sharpe = sortino = None
        risk_samples = 0
        interval = float(cfg("metrics", "risk_interval_minutes", default=5))
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("metrics.risk_interval_minutes must be positive")
        if initial_capital is not None and initial_capital > 0:
            equity = initial_capital + cum_pnl
            peaks = np.maximum.accumulate(equity)
            mdd = round(float(np.max((peaks - equity) / peaks)), 6)
            # Fixed intraday samples plus a provisional current candle, updated now.
            # Historical points are realized equity. Only the current point can
            # include live open PnL because SQLite has no historical mark-to-market.
            closes = pd.to_datetime(df["close_date"], utc=True, format="mixed")
            opens = pd.to_datetime(df["open_date"], utc=True, format="mixed")
            now = pd.Timestamp(as_of or datetime.now(timezone.utc))
            if now.tzinfo is None:
                now = now.tz_localize("UTC")
            now = now.tz_convert("UTC")
            frequency = pd.Timedelta(minutes=interval)
            start = pd.Timestamp(window_start or opens.min()).floor(frequency)
            boundaries = pd.date_range(start + frequency, now.floor(frequency), freq=frequency)
            if now > start and (len(boundaries) == 0 or boundaries[-1] < now):
                boundaries = boundaries.append(pd.DatetimeIndex([now]))
            if len(boundaries):
                indices = np.searchsorted(pd.DatetimeIndex(closes).as_unit("ns").asi8,
                                          boundaries.as_unit("ns").asi8, side="right")
                balances = initial_capital + np.r_[0.0, cum_pnl[indices]]
                if live_open_pnl is not None:
                    balances[-1] += live_open_pnl
                if np.all(balances[:-1] > 0):
                    returns = np.diff(balances) / balances[:-1]
                    risk_samples = len(returns)
                    if risk_samples >= 2:
                        mean_return = float(np.mean(returns))
                        std_return = float(np.std(returns, ddof=1))
                        downside = float(np.sqrt(np.mean(np.minimum(returns, 0) ** 2)))
                        if std_return > 0:
                            sharpe = round(mean_return / std_return * math.sqrt(365 * 24 * 60 / interval), 4)
                        if downside > 0:
                            sortino = round(mean_return / downside * math.sqrt(365 * 24 * 60 / interval), 4)

        # Expectancy
        avg_win  = round(float(np.mean(wins)), 6) if len(wins) else 0.0
        avg_loss = round(float(np.mean(loss)), 6) if len(loss) else 0.0
        expectancy = round(float(np.mean(p)), 6)

        # ── Total PnL (USDT) ──────────────────────────────────────
        total_pnl = round(float(np.sum(abs_)), 4)

        # ── Exit reason breakdown ─────────────────────────────────
        exit_reasons: dict = {}
        if "exit_reason" in df.columns:
            for reason, grp in df.groupby("exit_reason"):
                grp_p = grp["profit_ratio"].astype(float).values
                exit_reasons[str(reason)] = {
                    "count":    int(len(grp_p)),
                    "win_rate": round(float(np.mean(grp_p > 0)), 3),
                    "avg_pct":  round(float(np.mean(grp_p)) * 100, 3),
                }

        # ── Direction split ───────────────────────────────────────
        long_wr  = short_wr = None
        if "is_short" in df.columns:
            longs  = df[df["is_short"] == 0]["profit_ratio"].astype(float).values
            shorts = df[df["is_short"] == 1]["profit_ratio"].astype(float).values
            long_wr  = round(float(np.mean(longs  > 0)), 3) if len(longs)  else None
            short_wr = round(float(np.mean(shorts > 0)), 3) if len(shorts) else None

        # ── Entry tag breakdown ───────────────────────────────────
        enter_tags: dict = {}
        if "enter_tag" in df.columns:
            for tag, grp in df.groupby("enter_tag"):
                if not tag:
                    continue
                grp_p = grp["profit_ratio"].astype(float).values
                enter_tags[str(tag)] = {
                    "count":    int(len(grp_p)),
                    "win_rate": round(float(np.mean(grp_p > 0)), 3),
                    "avg_pct":  round(float(np.mean(grp_p)) * 100, 3),
                }

        # ── Per-pair breakdown ────────────────────────────────────
        pair_stats: dict = {}
        if "pair" in df.columns:
            for pair, grp in df.groupby("pair"):
                grp_p = grp["profit_ratio"].astype(float).values
                pair_stats[str(pair)] = {
                    "count":    int(len(grp_p)),
                    "win_rate": round(float(np.mean(grp_p > 0)), 3),
                    "total_pct":round(float(np.sum(grp_p))  * 100, 3),
                    "total_pnl":round(float(grp["profit_abs"].sum()), 4),
                }

        # ── Duration stats ────────────────────────────────────────
        dur_stats: dict = {}
        if "trade_duration_min" in df.columns:
            dur = df["trade_duration_min"].astype(float)
            dur_stats = {
                "avg_min":    round(float(dur.mean()), 1),
                "median_min": round(float(dur.median()), 1),
                "max_min":    round(float(dur.max()), 1),
            }

        # ── Funding fee impact (futures) ──────────────────────────
        funding_total = 0.0
        if "funding_fees" in df.columns:
            funding_total = round(float(df["funding_fees"].astype(float).sum()), 4)

        # ── Stop-loss analysis ────────────────────────────────────
        sl_hit_count = 0
        if "exit_reason" in df.columns:
            sl_hit_count = int(df["exit_reason"].str.contains(
                "stop_loss|stoploss|trailing", case=False, na=False
            ).sum())

        # ── Profit drawdown from peak ─────────────────────────────
        # Cumulative PnL curve, find peak, measure current drop from it
        peak_pnl   = float(np.max(cum_pnl)) if len(cum_pnl) else 0.0
        current_pnl = float(cum_pnl[-1]) if len(cum_pnl) else 0.0
        # Drawdown as % of peak (only meaningful when peak > 0)
        if peak_pnl > 0:
            pnl_drawdown_pct = round((peak_pnl - current_pnl) / peak_pnl * 100, 2)
        else:
            pnl_drawdown_pct = 0.0

        return {
            "metric_version":     3,
            "initial_capital":    initial_capital,
            "drawdown_basis":     "realized_equity_at_trade_close",
            "risk_basis":         "intraday_realized_history_provisional_current_equity",
            "risk_samples":       risk_samples,
            "risk_interval_minutes": interval,
            "risk_includes_current_open_pnl": live_open_pnl is not None,
            "profit_factor_no_losses": gross_loss == 0 and gross_profit > 0,
            "total":              n,
            "win_rate":           win_rate,
            "peak_pnl":           round(peak_pnl, 4),
            "current_pnl":        round(current_pnl, 4),
            "pnl_drawdown_pct":   pnl_drawdown_pct,
            "profit_factor":  profit_factor,
            "sharpe":         sharpe,
            "sortino":        sortino,
            "max_drawdown":   mdd,
            "total_pnl":      total_pnl,
            "expectancy":     expectancy,
            "expectancy_abs": round(float(np.mean(abs_)), 4),
            "avg_win":        avg_win,
            "avg_loss":       avg_loss,
            "gross_profit":   round(gross_profit, 4),
            "gross_loss":     round(-gross_loss, 4),
            "long_wr":        long_wr,
            "short_wr":       short_wr,
            "exit_reasons":   exit_reasons,
            "enter_tags":     enter_tags,
            "pair_stats":     pair_stats,
            "duration":       dur_stats,
            "funding_total":  funding_total,
            "sl_hit_count":   sl_hit_count,
        }

    def _consecutive_losses(self, df: pd.DataFrame) -> int:
        """Count trailing consecutive losing trades."""
        if df.empty:
            return 0
        profits = df["profit_ratio"].astype(float).values[::-1]
        count = 0
        for p in profits:
            if p < 0:
                count += 1
            else:
                break
        return count

    @staticmethod
    def _empty_snapshot() -> dict:
        return {
            "total_closed": 0, "total_open": 0,
            "consecutive_losses": 0,
            "metrics": {}, "recent": [],
        }
