"""
autoevolve/orchestrator.py
==========================
Main control loop for the AutoEvolve system.

Responsibilities:
  1. Monitor FreqTrade SQLite for trade trigger conditions
  2. Detect N consecutive losses → call LLM → deploy new generation
  3. Monitor post-deploy trades → confirm or rollback
  4. Process real-time control commands from the dashboard
  5. Expose _handle_strategy_error() for FTHealthMonitor to call

FT process health (10 s ping + auto-fix) is handled by ft_monitor.py.
"""
from __future__ import annotations

import logging
import time
import traceback
import threading
import queue
import hashlib
import re
from functools import wraps
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .utils import (
    cfg, load_config, local_str, append_log, as_utc,
    write_state, read_state, consume_control,
    CONTROL_EVENT,
)
from .harvester import Harvester
from .improver  import LLMImprover
from .deployer  import Deployer, CheckpointManager, FTManager
from .journal   import (
    Journal,
    EV_TRIGGERED, EV_DEPLOYED, EV_CONFIRMED,
    EV_ROLLED_BACK, EV_SKIPPED, EV_LLM_FAILED, EV_FT_ERR_FIXED,
)
from .strategy_template import baseline_template

logger = logging.getLogger("autoevolve.orchestrator")


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._operation_lock:
            return method(self, *args, **kwargs)
    return call


class Orchestrator:
    """
    Main event loop.  main.py calls _tick() in a loop.
    """

    MAX_FIX_ATTEMPTS = 5
    _operation_lock = threading.RLock()

    def __init__(self, monitor=None):
        self.harvester   = Harvester()
        self.checkpoints = CheckpointManager()
        self.deployer    = Deployer(self.checkpoints)
        self.improver    = LLMImprover()
        self.journal     = Journal()
        self.ft          = FTManager()
        self._monitor    = monitor
        if monitor is not None:
            monitor.on_strategy_error = self._queue_strategy_error
            monitor.on_strategy_healthy = self._strategy_healthy

        self._paused:         bool             = False
        self._monitoring:     bool             = False
        self._last_evo:       Optional[datetime] = None
        self._deploy_at:      Optional[str]    = None
        self._current_gen:    int              = self.checkpoints.latest_gen()

        # FT error auto-fix state (written by _handle_strategy_error)
        self._fix_attempts:   int  = 0
        self._last_error_sig: str  = ""
        self._last_open_trade: datetime = datetime.now().astimezone()  # last time an open trade was seen
        self._evolving:       bool     = False  # True while LLM call in progress
        self._stop_event = threading.Event()
        self._wake_tick = threading.Event()
        self._worker_controls = queue.Queue()
        self._control_worker_active = False

        self._ensure_baseline()

        # Read persistent desired states (survive restarts)
        stale = read_state()
        self._pending_error = stale.get("pending_strategy_error")
        self._fix_attempts = stale.get("ft_error_count", 0)
        self._last_error_sig = stale.get("ft_error_signature", "")
        self._repair_verified = False
        self._repair_verify_after = stale.get("ft_fix_verify_after")
        saved_gen = stale.get("current_gen")
        if isinstance(saved_gen, int) and self.checkpoints.load_code(saved_gen):
            self._current_gen = saved_gen
        # Resume evaluation and cooldown using the persisted deployment window.
        if stale.get("current_gen") == self._current_gen:
            self._deploy_at = stale.get("deploy_at")
            self._monitoring = bool(stale.get("monitoring") and self._deploy_at)
        if stale.get("last_evo_at"):
            self._last_evo = as_utc(stale["last_evo_at"])
        ft_desired     = stale.get("ft_desired",     "stopped")
        evolve_desired = stale.get("evolve_desired", "stopped")

        self._paused = (evolve_desired != "running")

        # Check if FT is actually alive right now (before clearing stale PID)
        ft_actually_running = self.ft.is_running()

        # Preserve PID and start time if FT is already running — clearing them
        # would leave the dashboard without uptime info after an AE restart.
        prev_state = stale if isinstance(stale, dict) else {}
        restored_ft_pid        = prev_state.get("ft_pid")        if ft_actually_running else None
        restored_ft_started_at = prev_state.get("ft_started_at") if ft_actually_running else None

        write_state({
            "current_gen":    self._current_gen,
            "status":         "paused" if self._paused else "monitoring" if self._monitoring else "running",
            "paused":         self._paused,
            "monitoring":     self._monitoring,
            "ft_running":     ft_actually_running,
            "ft_pid":         restored_ft_pid,
            "ft_status":      "stopped" if not ft_actually_running else "running",
            "ft_started_at":  restored_ft_started_at,
            "ft_error":       None,
            "ft_error_full":  None,
            "ft_error_count": self._fix_attempts,
            "ft_desired":     ft_desired,
            "evolve_desired": evolve_desired,
            "orch_started":   local_str(),
            "orch_alive":     local_str(),
        })

        # If FT is running but start time was never recorded, stamp it now
        if ft_actually_running and not restored_ft_started_at:
            write_state({"ft_started_at": local_str()})

        self._start_ft_on_run = ft_desired == "running" and not ft_actually_running
        if self._start_ft_on_run:
            append_log("INFO", "FreqTrade auto-start scheduled for the control worker")
        elif ft_desired == "running" and ft_actually_running:
            append_log("INFO", "ft_desired=running — FreqTrade already running, not restarting")

        append_log("INFO",
            f"Orchestrator initialised — gen {self._current_gen} "
            f"ft_desired={ft_desired} evolve_desired={evolve_desired}")

    # ── Main loop ──────────────────────────────────────────────
    def run(self, poll: int = 60) -> None:
        append_log("INFO", f"AutoEvolve loop started (poll={poll}s)")
        self._control_worker_active = True
        self._control_thread = threading.Thread(target=self._control_loop, daemon=True, name="control-worker")
        self._control_thread.start()
        while not self._stop_event.is_set():
            self._wake_tick.clear()
            try:
                self._tick()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                msg = f"Tick error: {e}"
                logger.error(msg, exc_info=True)
                append_log("ERROR", msg)
            write_state({"orch_alive": local_str()})  # heartbeat — written even during LLM
            self._wake_tick.wait(poll)

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_tick.set()
        CONTROL_EVENT.set()
        worker = getattr(self, "_control_thread", None)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2)

    def _control_loop(self) -> None:
        while not self._stop_event.is_set():
            CONTROL_EVENT.clear()
            try:
                cmd = consume_control()
                if cmd:
                    if cmd.get("action") in ("force_evolve", "rollback", "reload_config"):
                        self._worker_controls.put(cmd)
                        self._wake_tick.set()
                    else:
                        self._handle_control(cmd)
                    continue
                if getattr(self, "_start_ft_on_run", False):
                    self._start_ft_on_run = False
                    if read_state().get("ft_desired") == "running":
                        self.ft.start()
                    continue
            except Exception as exc:
                append_log("ERROR", f"Control command failed: {exc}")
            CONTROL_EVENT.wait(0.5)

    # ── Single tick (called by main.py every poll seconds) ────
    @_serialized
    def _tick(self) -> None:
        load_config()
        write_state({"orch_alive": local_str()})
        self._handle_control()
        pending = getattr(self, "_pending_error", None)
        if pending:
            self._pending_error = None
            write_state({"pending_strategy_error": None})
            source_gen = pending.pop("source_gen", self._current_gen)
            if source_gen == self._current_gen and read_state().get("ft_desired", "running") == "running":
                self._handle_strategy_error(**pending)
                return
        if getattr(self, "_repair_verified", False):
            self._repair_verified = False
            self._fix_attempts = 0
            self._last_error_sig = ""
            write_state({"ft_error_count": 0, "ft_error_signature": "", "ft_error": None, "ft_error_full": None})

        ft_running = self.ft.is_running()
        write_state({"ft_running": ft_running})

        # ── Always refresh metrics regardless of state ───────────
        # (paused and monitoring both previously skipped this, leaving dashboard stale)
        _snap_always = self._snapshot()
        write_state({
            "total_trades":  _snap_always.get("total_closed", 0),
            "open_trades":      _snap_always.get("total_open", 0),
            "open_trades_list": _snap_always.get("open_list", []),
            "metrics":       _snap_always.get("metrics", {}),
            "recent_trades": [t for t in _snap_always.get("recent", []) if not t.get("open", False)],
            "snapshot_at":   local_str(),
        })

        # ── Always update drawdown display values ─────────────
        # Must happen before any early return (paused / monitoring) so the
        # dashboard always shows live closed+open PnL regardless of state.
        _dd_pct_always = cfg("trigger", "profit_drawdown_pct", default=0)
        _dd_min_always = cfg("trigger", "profit_drawdown_min_trades", default=5)
        if _dd_pct_always > 0:
            _always_metrics   = _snap_always.get("metrics", {})
            _always_closed    = round(float(_always_metrics.get("current_pnl") or 0.0), 4)
            _always_open      = _snap_always.get("open_pnl")
            _always_open      = float(_always_open) if _always_open is not None else None
            _always_total     = round(_always_closed + _always_open, 4) if _always_open is not None else None
            _always_threshold = round(_always_closed * (1 - _dd_pct_always / 100.0), 4)
            _always_total_cnt = _snap_always.get("total_closed", 0)
            if _always_closed > 0 and _always_open is not None and _always_open < 0:
                _always_disp_pct = round(-_always_open / _always_closed * 100, 2)
            else:
                _always_disp_pct = 0.0
            write_state({"trigger_status": {
                **read_state().get("trigger_status", {}),
                "dd_threshold_pct": _dd_pct_always,
                "dd_closed_pnl":    _always_closed,
                "dd_open_pnl":      _always_open,
                "dd_total_pnl":     _always_total,
                "dd_threshold_val": _always_threshold,
                "dd_display_pct":   _always_disp_pct if _always_total_cnt >= _dd_min_always and _always_open is not None else None,
                "dd_trades_total":  _always_total_cnt,
            }})

        if self._paused:
            write_state({"paused": True, "status": "paused", "evolve_desired": "stopped"})
            return

        write_state({"paused": False})

        # ── Rollback monitoring window ─────────────────────────
        if self._monitoring:
            self._check_rollback()
            return

        # ── Evolution trigger ──────────────────────────────────
        loss_threshold = cfg("trigger", "consecutive_losses", default=3)
        min_t      = cfg("trigger", "min_trades_before_trigger", default=10)
        cooldown   = cfg("trigger", "cooldown_minutes",          default=60)
        dd_pct     = cfg("trigger", "profit_drawdown_pct",        default=0)
        dd_min     = cfg("trigger", "profit_drawdown_min_trades", default=5)
        idle_min   = cfg("trigger", "idle_trigger_minutes",       default=0)

        snap = self._snapshot(self._deploy_at) if self._deploy_at else _snap_always
        losses = snap.get("consecutive_losses", 0)
        total  = snap.get("total_closed", 0)

        # Compute countdown to next possible evolution
        cooldown_remaining = 0
        if self._last_evo:
            elapsed_min = (datetime.now().astimezone() - self._last_evo).total_seconds() / 60
            cooldown_remaining = max(0, round(cooldown - elapsed_min, 1))

        # FT uptime
        ft_pid = read_state().get("ft_pid")
        ft_started = read_state().get("ft_started_at", "")

        # Full trigger status — everything the dashboard needs to show
        write_state({
            "status":               "running",
            "current_gen":          self._current_gen,
            "consecutive_losses":   losses,
            "trigger_threshold":    loss_threshold,
            "evaluation_total_trades": total,
            "evaluation_metrics":   snap.get("metrics", {}),
            "snapshot_at":          local_str(),
            "cooldown_remaining":   cooldown_remaining,
            "last_evo_at":          self._last_evo.isoformat() if self._last_evo else None,
            # Trigger context for dashboard
            "trigger_status": {
                "cooldown_remaining_min": cooldown_remaining,
                "cooldown_total_min":     cooldown,
                "loss_current":           losses,
                "loss_threshold":         loss_threshold,
                "trades_total":           total,
                "trades_needed":          max(0, min_t - total),
                "loss_min_trades":        min_t,
                "in_cooldown":            cooldown_remaining > 0,
                "loss_trigger_ready":     total >= min_t and cooldown_remaining == 0,
                "dd_threshold_pct":  dd_pct,
                "dd_min_trades":     dd_min,
                "idle_threshold_min": idle_min if idle_min > 0 else None,
                "dd_closed_pnl":     0.0,
                "dd_open_pnl":       0.0,
                "dd_total_pnl":      0.0,
                "dd_threshold_val":  0.0,
                "dd_display_pct":    None,
            },
        })

        # ── Cooldown check (shared by all triggers) ────────────
        def _in_cooldown() -> bool:
            if self._last_evo is None:
                return False
            elapsed = (datetime.now().astimezone() - self._last_evo).total_seconds() / 60
            remaining = cooldown - elapsed
            if remaining > 0:
                write_state({"cooldown_remaining_min": round(remaining, 1)})
                return True
            write_state({"cooldown_remaining_min": 0})
            return False

        # ── Track last trade entry time (from DB, not open count) ─
        # Idle trigger should fire when no NEW trade was opened — having 3
        # open trades doesn't mean the strategy is actively entering positions.
        last_entry_str = snap.get("last_entry_date", "")
        if last_entry_str:
            try:
                last_entry_dt = as_utc(last_entry_str)
                if last_entry_dt > self._last_open_trade:
                    self._last_open_trade = last_entry_dt
            except Exception:
                pass

        # ── Idle trigger: no new trade entry for X minutes ──────
        idle_minutes = idle_min
        if idle_minutes > 0 and ft_running:
            idle_elapsed = (
                datetime.now().astimezone() - self._last_open_trade
            ).total_seconds() / 60

            # Suppress idle trigger if all slots are full — strategy can't open
            # new trades when max_open_trades is reached, so idleness is expected.
            slots_current, slots_max = self.deployer.ft.api_slot_count()
            slots_full = (slots_max > 0 and slots_current >= slots_max)

            idle_trigger_ready = idle_elapsed >= idle_minutes and cooldown_remaining == 0 and not slots_full
            write_state({"idle_minutes": round(idle_elapsed, 1),
                         "idle_trigger_minutes": idle_minutes})
            write_state({"trigger_status": {
                **read_state().get("trigger_status", {}),
                "idle_elapsed_min":   round(idle_elapsed, 1),
                "idle_threshold_min": idle_minutes,
                "idle_trigger_ready": idle_trigger_ready,
                "slots_full":         slots_full,
                "slots_current":      slots_current if slots_current >= 0 else None,
                "slots_max":          slots_max     if slots_max     >= 0 else None,
            }})
            if idle_elapsed >= idle_minutes and not _in_cooldown():
                if slots_full:
                    logger.debug(f"Idle trigger suppressed: slots full ({slots_current}/{slots_max})")
                else:
                    msg = (f"IDLE TRIGGER: no new trade entry for "
                           f"{idle_elapsed:.1f} min (threshold={idle_minutes}) "
                           f"-> evolving from gen {self._current_gen}")
                    logger.warning(msg); append_log("WARNING", msg)
                    self.journal.record(EV_TRIGGERED, self._current_gen,
                                        {"reason": "idle", "idle_minutes": idle_elapsed,
                                         "metrics": snap.get("metrics", {})})
                    self._evolve(snap, "idle_no_open_trades")
                    return

        # Write idle=disabled state when not configured
        if not idle_minutes:
            write_state({"trigger_status": {
                **read_state().get("trigger_status", {}),
                "idle_elapsed_min":   None,
                "idle_threshold_min": None,
                "idle_trigger_ready": False,
            }})

        # ── Drawdown trigger ─────────────────────────────────────────────────
        #
        # Logic: compare total equity (closed PnL + open unrealized PnL) against
        # a floor derived from closed PnL alone.
        #
        #   closed_pnl = sum(close_profit_abs) for all closed trades  [USDT]
        #   open_pnl   = sum(profit_abs) for all open trades via /status [USDT]
        #   total_pnl  = closed_pnl + open_pnl
        #   threshold  = closed_pnl × (1 - dd_pct/100)
        #   TRIGGER when: total_pnl < threshold
        #
        # Intuition: open losses must eat more than dd_pct% of closed profits to fire.
        # Requires positive closed profit and available open PnL.
        if dd_pct > 0:
            metrics      = snap.get("metrics", {})
            closed_pnl   = round(float(metrics.get("current_pnl") or 0.0), 4)
            open_pnl = snap.get("open_pnl")
            total_pnl = round(closed_pnl + open_pnl, 4) if open_pnl is not None else None
            pnl_floor = round(closed_pnl * (1 - dd_pct / 100.0), 4)

            # Display pct: when closed > 0, show how much open losses eat into it.
            # Formula: -open_pnl / closed_pnl * 100  (positive = losing ground)
            if closed_pnl > 0 and open_pnl is not None and open_pnl < 0:
                dd_display_pct = round(-open_pnl / closed_pnl * 100, 2)
            else:
                dd_display_pct = 0.0

            triggered = (total >= dd_min and closed_pnl > 0 and total_pnl is not None
                         and total_pnl < pnl_floor and cooldown_remaining == 0)

            _dd_status = {
                "dd_threshold_pct": dd_pct,
                "dd_closed_pnl":    closed_pnl,
                "dd_open_pnl":      open_pnl,
                "dd_total_pnl":     total_pnl,
                "dd_threshold_val": pnl_floor,
                "dd_display_pct":   dd_display_pct if total >= dd_min and open_pnl is not None else None,
                "dd_trades_total":  total,
                "dd_trigger_ready": triggered,
            }
            write_state({"trigger_status": {
                **read_state().get("trigger_status", {}),
                **_dd_status,
            }})

            if triggered:
                reason = f"profit_drawdown_open_erased_{dd_pct}pct_of_closed"
                msg = (f"TRIGGER: profit drawdown — total {total_pnl:.4f} < threshold {pnl_floor:.4f} "
                       f"(closed={closed_pnl:.4f} open={open_pnl:.4f} dd_pct={dd_pct}%) "
                       f"-> evolving from gen {self._current_gen}")
                logger.warning(msg); append_log("WARNING", msg)
                self.journal.record(EV_TRIGGERED, self._current_gen, {
                    "reason": reason,
                    "closed_pnl": closed_pnl, "open_pnl": open_pnl,
                    "total_pnl": total_pnl, "threshold": pnl_floor,
                    "metrics": snap.get("metrics", {}),
                })
                self._evolve(snap, reason)
                return

        # ── Loss trigger ────────────────────────────────────────
        if total < min_t:
            write_state({"waiting_for_trades": min_t - total})
            return

        write_state({"waiting_for_trades": 0})

        if _in_cooldown():
            return

        if losses >= loss_threshold:
            reason = f"{losses}_consecutive_losses"
            msg = (f"TRIGGER: {losses} consecutive losses "
                   f"-> evolving from gen {self._current_gen}")
            logger.warning(msg); append_log("WARNING", msg)
            self.journal.record(EV_TRIGGERED, self._current_gen,
                                {"losses": losses, "metrics": snap.get("metrics", {})})
            self._evolve(snap, reason)
            return

        # (drawdown trigger now runs earlier, before trade gate)

    # ── Strategy error handler (called from ft_monitor.py too) ─
    def _queue_strategy_error(self, excerpt: str, crashed: bool = False) -> None:
        pending = {"excerpt": excerpt, "crashed": crashed, "source_gen": self._current_gen}
        if pending != getattr(self, "_pending_error", None):
            self._repair_verified = False
            self._pending_error = pending
            write_state({"pending_strategy_error": pending})

    def _strategy_healthy(self) -> None:
        after = getattr(self, "_repair_verify_after", None)
        if after and datetime.now(timezone.utc) < as_utc(after):
            return
        if self._fix_attempts and not getattr(self, "_pending_error", None):
            self._repair_verified = True

    @_serialized
    def _handle_strategy_error(self, excerpt: str, crashed: bool = False) -> None:
        try:
            self._repair_strategy_error(excerpt, crashed)
        finally:
            if read_state().get("status") == "fixing_ft_error":
                write_state({"status": "repair_failed"})

    def _repair_strategy_error(self, excerpt: str, crashed: bool = False) -> None:
        """
        Called by FTHealthMonitor when a strategy-caused error is detected.
        Calls the LLM to fix the code and redeploys.
        Retries up to MAX_FIX_ATTEMPTS before giving up.
        """
        exceptions = re.findall(r"(?m)^\s*[A-Za-z_]*(?:Error|Exception):[^\n]*", excerpt)
        stable = exceptions[-1] if exceptions else re.sub(r"\d{4}-\d{2}-\d{2}\s+[\d:,.+ -]+", "", excerpt)
        sig = hashlib.sha256(stable.strip().encode()).hexdigest()
        if sig == self._last_error_sig:
            if self._fix_attempts >= self.MAX_FIX_ATTEMPTS:
                msg = (f"❌ Max FT error fix attempts "
                       f"({self.MAX_FIX_ATTEMPTS}) reached — manual intervention required.")
                logger.error(msg); append_log("ERROR", msg)
                write_state({"ft_status": "error_max_retries", "ft_error": excerpt[:300], "ft_error_full": excerpt})
                return
        else:
            self._fix_attempts   = 0
            self._last_error_sig = sig

        self._fix_attempts += 1
        write_state({
            "status":         "fixing_ft_error",
            "ft_error":       excerpt[:300],      # short version for pill
            "ft_error_full":  excerpt,             # full for error panel
            "ft_error_count": self._fix_attempts,
            "ft_error_signature": sig,
        })

        crash_or_live = "crashed" if crashed else "running but erroring"
        msg = (f"⚠ FT strategy error detected ({crash_or_live}) "
               f"— fix attempt {self._fix_attempts}/{self.MAX_FIX_ATTEMPTS} — calling LLM…")
        logger.warning(msg); append_log("WARNING", msg)

        code = self._load_current_code()
        if not code:
            append_log("ERROR", "Cannot load strategy code for error fix")
            return

        perf = self._snapshot(self._deploy_at)
        perf["ft_error_context"] = {
            "error_excerpt": excerpt,
            "ft_state":      crash_or_live,
            "fix_attempt":   self._fix_attempts,
            "instruction": (
                "CRITICAL: FreqTrade is failing due to a STRATEGY CODE ERROR. "
                "Your PRIMARY task is to FIX this error so FreqTrade can run. "
                "Performance optimisation is secondary — fix the code first."
            ),
        }

        # Fix attempts overwrite the SAME broken generation — gen number only
        # advances once when the evolution first deployed. Fixes are patches on
        # that gen, not new generations, so the counter doesn't burn numbers.
        broken_gen = self._current_gen   # the gen that has the error
        new_code = self.improver.improve(
            code    = code,
            perf    = perf,
            gen     = broken_gen,        # same gen, just fixing it
            reason  = f"ft_error_fix_attempt_{self._fix_attempts}",
            history = self.journal.history_for_llm(),
        )

        if not new_code:
            append_log("ERROR", f"LLM fix failed (attempt {self._fix_attempts})")
            self.journal.record(EV_LLM_FAILED, self._current_gen,
                                {"reason": "ft_error_fix", "error": excerpt[:200]})
            return

        # Strip backslashes from excerpt used in changelog — Windows paths
        # (e.g. D:/Python/freqtrade) in re.sub replacement strings cause re.error
        safe_excerpt = excerpt[:120].replace("\\", "/").replace("\r", "").replace("\n", " ")
        changelog = f"Auto-fix gen {broken_gen} (attempt {self._fix_attempts}): {safe_excerpt}"
        if not self.deployer.deploy(new_code, broken_gen, perf, "ft_error_fix", changelog):
            append_log("ERROR", f"FT error fix deployment failed for gen {broken_gen}")
            return
        # _current_gen stays the same — we fixed the broken gen, not created a new one
        self._deploy_at = read_state().get("deploy_at") or self._deploy_at
        self._monitoring = True
        timeframe = getattr(self.improver, "last_validated_timeframe", "15m")
        match = re.fullmatch(r"(\d+)([smhdw])", timeframe) if isinstance(timeframe, str) else None
        seconds = int(match[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[match[2]] if match else 900
        self._repair_verify_after = (datetime.now(timezone.utc) + timedelta(seconds=max(90, seconds) + 30)).isoformat()

        self.journal.record(EV_FT_ERR_FIXED, broken_gen, {
            "metrics":       perf.get("metrics", {}),
            "changelog":     changelog,
            "error_excerpt": excerpt[:200],
            "attempt":       self._fix_attempts,
        })
        write_state({
            "status":            "running",
            "current_gen":       broken_gen,
            "ft_error":          None,
            "ft_error_full":     None,
            "ft_error_count":    self._fix_attempts,
            "monitoring": True,
            "ft_fix_verify_after": self._repair_verify_after,
        })
        append_log("INFO",
            f"✅ FT error fix deployed gen {broken_gen} — resuming…")

    # ── Evolution ──────────────────────────────────────────────
    def _snapshot(self, since: Optional[str] = None) -> dict:
        """Use one complete DB snapshot and attach explicitly available live PnL."""
        profits = self.deployer.ft.api_open_trade_profits() if self.harvester.open_trade_count() else []
        return self.harvester.snapshot(since=since, open_profits=profits)

    @_serialized
    def _evolve(self, snap: dict, reason: str) -> None:
        # Refresh the entire evaluation snapshot before recording the trigger context.
        snap = {**snap, **self._snapshot(self._deploy_at)}
        if self._evolving:
            append_log("WARNING", "Evolution already in progress — skipping")
            return
        self._evolving = True
        self._last_evo = datetime.now().astimezone()
        try:
            self._do_evolve(snap, reason)
        finally:
            self._evolving = False

    def _do_evolve(self, snap: dict, reason: str) -> None:
        write_state({"status": "evolving"})

        code = self._load_current_code()
        if not code:
            msg = "Cannot read current strategy — skipping evolution"
            logger.error(msg); append_log("ERROR", msg)
            self.journal.record(EV_SKIPPED, self._current_gen, {"reason": "no_code"})
            write_state({"status": "running"})
            return

        snap["evolution_history"] = self.journal.history_for_llm()
        new_gen = self.checkpoints.next_gen()
        append_log("INFO", f"Calling LLM for generation {new_gen}...")
        write_state({"status": "evolving", "evolving_to_gen": new_gen})

        new_code = self.improver.improve(
            code    = code,
            perf    = snap,
            gen     = new_gen,
            reason  = reason,
            history = snap["evolution_history"],
        )
        if not new_code:
            msg = "LLM returned no valid code — skipping evolution"
            logger.error(msg); append_log("ERROR", msg)
            self.journal.record(EV_LLM_FAILED, self._current_gen, {"reason": reason})
            write_state({"status": "running"})
            return

        changelog   = self._extract_changelog(new_code)
        llm_model   = getattr(self.improver, "last_used_model",    "unknown")
        llm_provider= getattr(self.improver, "last_used_provider",  "unknown")
        deployed    = self.deployer.deploy(new_code, new_gen, snap, reason, changelog,
                                           llm_model=llm_model, llm_provider=llm_provider)

        if deployed:
            # Keep the ledger intact. Generation evaluation uses a timestamp window.

            now = read_state().get("deploy_at") or local_str()

            # Start a new evaluation window while retaining the account ledger.
            self._current_gen     = new_gen
            self._deploy_at       = now
            self._last_evo = as_utc(now)
            self._monitoring      = True
            self._fix_attempts    = 0
            self._last_error_sig  = ""
            self._last_open_trade = datetime.now().astimezone()  # idle clock starts fresh

            dd_pct  = cfg("trigger", "profit_drawdown_pct",        default=0)
            dd_min  = cfg("trigger", "profit_drawdown_min_trades", default=5)
            min_t   = cfg("trigger", "min_trades_before_trigger", default=10)
            idle_min = cfg("trigger", "idle_trigger_minutes",      default=0)
            cooldown = cfg("trigger", "cooldown_minutes",          default=60)

            write_state({
                "status":            "monitoring",
                "monitoring":         True,
                "evaluation_metrics": {},
                "evaluation_total_trades": 0,
                "current_gen":        new_gen,
                "deploy_at":          self._deploy_at,
                "last_evo_at":        self._last_evo.isoformat(),
                "last_changelog":     changelog,
                "evolving_to_gen":    None,
                "ft_error":           None,
                "ft_error_full":      None,
                "ft_error_count":     0,
                "consecutive_losses": 0,
                "waiting_for_trades": min_t,
                # Reset trigger status panel to clean post-wipe values
                "trigger_status": {
                    "cooldown_remaining_min": cooldown,
                    "cooldown_total_min":     cooldown,
                    "loss_current":           0,
                    "loss_threshold":         cfg("trigger", "consecutive_losses", default=3),
                    "trades_total":           0,
                    "trades_needed":          min_t,
                    "trades_min":             min_t,
                    "in_cooldown":            True,
                    "loss_trigger_ready":     False,
                    "dd_threshold_pct":  dd_pct,
                    "dd_min_trades":     dd_min,
                    "dd_closed_pnl":     0.0,
                    "dd_open_pnl":       0.0,
                    "dd_total_pnl":      0.0,
                    "dd_threshold_val":  0.0,
                    "dd_display_pct":    None,
                    "dd_trigger_ready":  False,
                    "idle_threshold_min":     idle_min if idle_min > 0 else None,
                    "idle_elapsed_min":       0.0,
                    "idle_trigger_ready":     False,
                    "slots_full":             False,
                },
            })
            self.journal.record(EV_DEPLOYED, new_gen, {
                "metrics":   snap.get("metrics", {}),
                "changelog": changelog,
                "trigger":   reason,
            })
            n = cfg("rollback", "evaluate_after_n_trades", default=5)
            append_log("INFO", f"Gen {new_gen} deployed. Monitoring next {n} trades...")
        else:
            append_log("WARNING", f"Deployment of gen {new_gen} failed")
            write_state({"status": "running"})

    def _check_rollback(self) -> None:
        n     = cfg("rollback", "evaluate_after_n_trades", default=5)
        post  = self.harvester.trades_since(self._deploy_at or "")
        count = post.get("count", 0)
        write_state({"monitoring_trades": count, "monitoring_target": n,
                     "evaluation_metrics": post.get("metrics", {}),
                     "evaluation_total_trades": count})


        # Monitoring timeout: if no trades for too long, exit monitoring and re-enable idle trigger
        monitor_timeout = cfg("rollback", "monitoring_timeout_minutes", default=60)
        if self._deploy_at and monitor_timeout > 0:
            try:
                from .utils import local_now
                deploy_dt = datetime.fromisoformat(self._deploy_at.replace(" +", "+").replace(" -", "-"))
                elapsed_min = (local_now() - deploy_dt).total_seconds() / 60
            except Exception:
                elapsed_min = 0
            if elapsed_min >= monitor_timeout and count < n:
                append_log("WARNING",
                    f"Monitoring timeout ({monitor_timeout}min) with {count}/{n} trades — "
                    f"exiting monitoring, resetting idle timer")
                self._monitoring = False
                self._last_open_trade = local_now()  # reset idle clock
                write_state({"monitoring": False, "monitoring_trades": count, "status": "running",
                             "evaluation_outcome": "insufficient_trades"})
                return

        if count < n:
            return
        metrics = post.get("metrics", {})
        if metrics.get("max_drawdown") is None or metrics.get("win_rate") is None:
            write_state({"status": "evaluation_incomplete", "evaluation_outcome": "missing_metrics"})
            return

        append_log("INFO",
            f"Rollback evaluation: gen {self._current_gen} after {count} trades")

        if self.deployer.should_rollback(post):
            prev = read_state().get("parent_gen")
            if prev is None:
                prev = self._current_gen - 1
            if not self.deployer.rollback(prev):
                return
            self.checkpoints.save_evaluation(self._current_gen, post.get("metrics", {}), "rolled_back")
            self.journal.record(EV_ROLLED_BACK, self._current_gen, {
                "rolled_back_to": prev,
                "metrics":        post.get("metrics", {}),
                "reason":         "performance_below_threshold",
            })
            self._current_gen = prev
            self._deploy_at = local_str()
            write_state({"current_gen": prev, "deploy_at": self._deploy_at})
        else:
            self.checkpoints.save_evaluation(self._current_gen, post.get("metrics", {}), "confirmed")
            append_log("INFO",
                f"✅ Gen {self._current_gen} confirmed after {count} trades")
            self.journal.record(EV_CONFIRMED, self._current_gen,
                                {"metrics": post.get("metrics", {})})

        self._monitoring = False
        self._last_open_trade = datetime.now().astimezone()  # reset idle clock after monitoring
        write_state({"monitoring": False, "monitoring_trades": 0,
                     "status": "running"})

    # ── Control commands ───────────────────────────────────────
    def _handle_control(self, cmd: Optional[dict] = None) -> None:
        if cmd is None:
            if getattr(self, "_control_worker_active", False):
                try:
                    cmd = self._worker_controls.get_nowait()
                except queue.Empty:
                    return
            else:
                cmd = consume_control()
        if not cmd:
            return
        action = cmd.get("action", "")
        if action in ("start_ft", "stop_ft", "restart_ft"):
            latest = read_state().get("ft_control_id")
            if cmd.get("id") and latest != cmd["id"]:
                append_log("INFO", f"Superseded control command skipped: {action}")
                return
        append_log("INFO", f"Control command: {action}")

        if action == "pause":
            self._paused = True
            write_state({"paused": True, "status": "paused", "evolve_desired": "stopped"})
        elif action == "resume":
            self._paused = False
            write_state({"paused": False, "status": "running", "evolve_desired": "running"})
        elif action == "force_evolve":
            snap = self.harvester.snapshot()
            self._evolve(snap, "manual_force")
        elif action == "rollback":
            gen = cmd.get("generation", self._current_gen - 1)
            if gen >= 1:
                if not self.deployer.rollback(gen):
                    return
                self.journal.record(EV_ROLLED_BACK, self._current_gen,
                                    {"rolled_back_to": gen, "reason": "manual"})
                self._current_gen    = gen
                self._monitoring     = False
                self._deploy_at = local_str()
                write_state({"monitoring": False, "deploy_at": self._deploy_at})
                self._fix_attempts   = 0
                self._last_error_sig = ""
        elif action == "reload_config":
            load_config(force=True)
            append_log("INFO", "Config reloaded from disk")
            # Immediately push updated trigger values to state so dashboard
            # reflects new config without waiting for next tick (up to 60s)
            _threshold  = cfg("trigger", "consecutive_losses",        default=3)
            _min_t      = cfg("trigger", "min_trades_before_trigger", default=10)
            _cooldown   = cfg("trigger", "cooldown_minutes",          default=60)
            _idle       = cfg("trigger", "idle_trigger_minutes",      default=0)
            _mon_target   = cfg("rollback", "evaluate_after_n_trades", default=5)
            _dd_pct       = cfg("trigger", "profit_drawdown_pct",        default=0)
            _dd_min       = cfg("trigger", "profit_drawdown_min_trades", default=5)
            _cd_rem = 0
            if self._last_evo:
                elapsed = (datetime.now().astimezone() - self._last_evo).total_seconds() / 60
                _cd_rem = max(0, round(_cooldown - elapsed, 1))
            write_state({
                "trigger_threshold": _threshold,
                "trigger_status": {
                    **read_state().get("trigger_status", {}),
                    "cooldown_remaining_min": _cd_rem,
                    "cooldown_total_min":     _cooldown,
                    "loss_threshold":         _threshold,
                    "trades_min":             _min_t,
                    "idle_threshold_min":     _idle if _idle > 0 else None,
                    "loss_trigger_ready":     False,
                    "dd_threshold_pct":       _dd_pct,
                },
                "monitoring_target": _mon_target,
            })
        elif action == "start_ft":
            if not cmd.get("id"):
                write_state({"ft_desired": "running"})
            self.ft.start()
        elif action == "stop_ft":
            if not cmd.get("id"):
                write_state({"ft_desired": "stopped"})
            if not self.ft.stop():
                write_state({"ft_status": "stop_failed"})
                return
            self._fix_attempts   = 0
            self._last_error_sig = ""
            write_state({"ft_status": "stopped", "ft_error": None,
                         "ft_pid": None, "ft_running": False})
        elif action == "restart_ft":
            if not cmd.get("id"):
                write_state({"ft_desired": "running"})
            self.ft.restart()
        elif action == "reload_ft":
            if read_state().get("ft_desired") != "running":
                return
            ok = self.ft.api_reload()
            if not ok:
                self.ft.restart()

    # ── Helpers ───────────────────────────────────────────────
    def _load_current_code(self) -> Optional[str]:
        sname = cfg("freqtrade", "strategy_name", default="AutoEvolveStrategy")
        dest  = Path(cfg("freqtrade", "strategies_dir", default="")).expanduser()
        f     = dest / f"{sname}.py"
        if f.exists():
            return f.read_text(encoding="utf-8")
        code = self.checkpoints.load_code(self._current_gen)
        if code:
            return code
        local = Path("strategies") / f"{sname}.py"
        return local.read_text(encoding="utf-8") if local.exists() else None

    def _extract_changelog(self, code: str) -> str:
        for line in code.split("\n")[:60]:
            if "changelog" in line.lower():
                return line.split(":", 1)[-1].strip().strip('"').strip("'")
        return "LLM improvement"

    def _ensure_baseline(self) -> None:
        load_config(force=True)
        sname    = cfg("freqtrade", "strategy_name", default="AutoEvolveStrategy")
        dest_raw = cfg("freqtrade", "strategies_dir", default="")
        if not dest_raw or not str(dest_raw).strip():
            append_log("WARNING", "freqtrade.strategies_dir not set in config.yaml")
            return

        dest   = Path(dest_raw).expanduser().resolve()
        target = dest / f"{sname}.py"
        append_log("INFO", f"strategies_dir → {dest}")

        if target.exists():
            append_log("INFO", f"Strategy found: {target}")
            return

        dest.mkdir(parents=True, exist_ok=True)
        code = None

        code = self.checkpoints.load_code(self._current_gen)
        if code:
            append_log("INFO",
                f"Restoring gen {self._current_gen} from checkpoint → {target}")

        if not code:
            for stale in [dest.parent / f"{sname}.py",
                          dest.parent.parent / f"{sname}.py"]:
                if stale.exists():
                    code = stale.read_text(encoding="utf-8")
                    append_log("WARNING",
                        f"Copying stale strategy {stale} → {target}")
                    break

        if not code:
            # Check if user provided a seed strategy file in config
            seed_path_raw = cfg("freqtrade", "initial_strategy_file", default="")
            if seed_path_raw:
                seed_path = Path(seed_path_raw).expanduser().resolve()
                if seed_path.exists():
                    code = seed_path.read_text(encoding="utf-8")
                    # Rename class if needed so it matches strategy_name
                    import re as _re
                    code = _re.sub(r"class \w+\(", f"class {sname}(", code, count=1)
                    append_log("INFO",
                        f"Seeding gen 1 from: {seed_path}")
                else:
                    append_log("WARNING",
                        f"initial_strategy_file not found: {seed_path} — using built-in template")

        if not code:
            code = baseline_template(sname)
            append_log("INFO", "Using built-in 15m baseline template")

        self.checkpoints.save(1, code, {}, "baseline", "Initial baseline")
        self._current_gen = 1
        append_log("INFO", f"Baseline strategy written → {target}")

        target.write_text(code, encoding="utf-8")
        append_log("INFO", f"Strategy written → {target}")
