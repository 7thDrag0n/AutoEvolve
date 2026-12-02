"""
autoevolve/improver.py
======================
Two-step LLM improvement engine:
  Step 1 (ANALYSE): LLM diagnoses the strategy weakness in plain English
                    and picks ONE concept to try this generation.
  Step 2 (CODE):    LLM implements the chosen concept, guided by step 1.

Config keys (all under llm:):
  provider          — anthropic / openai / openrouter / chutes / ollama
  timeout           — HTTP timeout seconds (default 600)
  exploration_mode  — conservative / adaptive / aggressive
  concepts_to_try   — list of technique names to rotate through
"""

from __future__ import annotations

import json
import ast
import subprocess
import tempfile
from pathlib import Path
import logging
import os
import re
import time
from typing import Optional

from .utils import cfg, append_log, read_state, local_str, BASE_DIR, STATE_DIR, ft_python, read_ft_config

logger = logging.getLogger("autoevolve.improver")
IMPROVER_VERSION = "v3-two-step"


def _llm_log(direction: str, provider: str, params: dict, content: str) -> None:
    """
    Write a single entry to logs/llm_conversations.log (rotating, max 10MB x 5).
    direction: "REQUEST" or "RESPONSE"
    params: dict of provider/model/temperature/etc
    content: the full prompt or full response text
    """
    import logging.handlers as _lh
    _log = logging.getLogger("autoevolve.llm_conversations")
    if not _log.handlers:
        log_dir = BASE_DIR / cfg("logging", "directory", default="logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        _h = _lh.RotatingFileHandler(
            log_dir / "llm_conversations.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        _h.setFormatter(logging.Formatter("%(message)s"))
        _log.addHandler(_h)
        _log.setLevel(logging.DEBUG)
        _log.propagate = False   # don't pollute main log

    sep = "=" * 80
    meta_lines = [f"  {k}: {v}" for k, v in params.items() if v is not None]
    entry = (
        f"\n{sep}\n"
        f"{local_str()} | {direction} | provider={provider}\n"
        + "\n".join(meta_lines) + "\n"
        f"{sep}\n"
        f"{content}\n"
    )
    _log.debug(entry)

# ══════════════════════════════════════════════════════════════
# Prompts
# ══════════════════════════════════════════════════════════════

_ANALYSE_SYSTEM = """\
You are a senior quantitative trading analyst reviewing a FreqTrade crypto futures strategy.
Your job is to diagnose what is WRONG and choose the single best improvement for this generation.

THINK STEP BY STEP:
1. Identify the PRIMARY metric failure (worst vs target).
2. Find the likely ROOT CAUSE by looking at exit_reasons, pair_stats, patterns.
   Treat causes as hypotheses: this analysis step has metrics, without source code.
3. Select ONE concept from the APPROVED TECHNIQUES list below that would address the root cause.
4. Explain in 3-5 sentences: what is broken, why, and exactly what to change.
5. Assess risk: what could go wrong with this change.

APPROVED TECHNIQUES (choose ONE):
{concepts}

OUTPUT FORMAT — respond with ONLY this JSON (no prose, no markdown):
{{
  "primary_weakness": "...",
  "root_cause": "...",
  "chosen_concept": "exact name from list above",
  "implementation_plan": "concrete description of what code to add/change",
  "expected_impact": "which metric improves and why",
  "risk": "what could go wrong"
}}
"""

_ANALYSE_USER = """\
CURRENT METRICS:
{perf}

EVOLUTION HISTORY (what was tried before and whether it helped):
{history}

EXPLORATION MODE: {mode}
{mode_guidance}
"""

_CODE_SYSTEM = """\
You are an advanced expert Python programmer with deep knowledge of the FreqTrade platform, cryptocurrency futures markets, math, finances, and quantitative trading strategies. You use all resources and techniques available for writing high-quality, production-grade Python code.

YOUR PRIMARY GOAL:
Maximise risk-adjusted returns: grow profit factor and win rate while keeping max drawdown low.
Use every legitimate FreqTrade capability available to achieve this — multi-timeframe analysis,
custom stoploss, dynamic leverage, custom_exit, confirm_trade_entry, informative pairs,
volatility filters, trend filters, volume filters, funding rate awareness, etc.
Every evolution must move measurably closer to the optimisation targets.
Code correctness is non-negotiable — a strategy that crashes earns nothing.

STRICT RULES:
1. Return ONLY valid Python — no markdown fences, no prose outside comments.
2. Class name MUST be exactly: {strategy_name}
3. INTERFACE_VERSION = 3 | can_short = True
4. Zero lookahead bias — signals use only data available at candle close.
5. Preserve ALL known FreqTrade method signatures: populate_indicators, populate_entry_trend,
   populate_exit_trend, custom_stoploss, leverage, custom_exit, confirm_trade_entry,
   plot_config, custom_stake_amount, informative_pairs.
6. Allowed imports: talib, pandas, numpy, scipy, and Python stdlib (logging, datetime,
   collections, typing, math, statistics, etc.) — use freely.
   For FreqTrade imports (examples: freqtrade.exchange, freqtrade.strategy etc): use ONLY
   imports you can verify exist in the FreqTrade source code or official documentation.
   Do NOT guess or invent import paths — if unsure whether a FreqTrade symbol exists,
   do not import it.
   Extra imports enabled by the operator: {extra_imports}
7. FORBIDDEN DataProvider calls — these do NOT exist and will crash FT:
   self.dp.market_pair_list, self.dp.get_pair_dataframe_with_candles,
   self.dp.get_analyzed_dataframe_between, self.dp.get_all_pair_dataframes.
   Only use: self.dp.get_pair_dataframe(pair, timeframe),
   self.dp.current_whitelist(), self.dp.runmode.
8. Start the file with this EXACT comment block (fill in the brackets):

# GENERATION_METADATA = {{
#   "generation": {gen},
#   "created_at": "AUTO",
#   "trigger": "{reason}",
#   "changelog": "[one line summary]"
# }}
# WHAT_CHANGED: [concrete description of what code changed]
# WHY: [reference specific numbers from the performance snapshot]
# HYPOTHESIS: [what metric should improve and by how much]
# RISK: [what could go wrong]

9. Return the complete, standalone strategy file, including unchanged methods and
   helpers. Do not import the previous strategy or refer to auxiliary files,
   omit sections, or use placeholders for existing code.

OPTIMISATION TARGETS (must beat all of these to be considered an improvement):
  Profit Factor  > {pf}  |  Sharpe  > {sh}  |  Win Rate  > {wr}  |  Max Drawdown  < {dd}
"""

_CODE_USER = """\
=== ANALYSIS (from step 1 — IMPLEMENT THIS) ===
Concept chosen: {chosen_concept}
Plan: {implementation_plan}
Expected impact: {expected_impact}
Risk to manage: {risk}

=== CURRENT STRATEGY CODE ===
{code}

=== PERFORMANCE SNAPSHOT ===
{perf}

Now return the complete improved strategy as pure Python only.
"""

# ── Mode guidance strings ──────────────────────────────────────
_MODE_GUIDANCE = {
    "conservative": (
        "Metrics are poor or recent gens degraded. "
        "PRIORITY: fix broken fundamentals first. "
        "Choose a concept that reduces losses or improves entry quality. "
        "Do NOT add complexity — simplify if needed."
    ),
    "adaptive": (
        "Metrics are acceptable. "
        "Try ONE new concept that could meaningfully improve the weakest metric. "
        "Build on what worked in previous generations."
    ),
    "aggressive": (
        "Metrics are good. "
        "Experiment boldly — try a complex technique that could unlock a step change. "
        "Acceptable risk of regression since we have rollback protection."
    ),
}

# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def _select_mode(perf: dict, history: str) -> str:
    """Pick exploration mode: override from config, or auto-select from metrics."""
    override = cfg("evolution", "exploration_mode", default="adaptive")
    if override in ("conservative", "aggressive"):
        return override

    # Auto: look at recent performance
    m  = perf.get("metrics", {})
    wr = m.get("win_rate",      0)
    pf = m.get("profit_factor")
    if pf is None:
        pf = float("inf") if m.get("profit_factor_no_losses") else 0
    dd = m.get("max_drawdown")
    targets = cfg("optimization", "targets", default={})
    wr_t = targets.get("win_rate",      0.52)
    pf_t = targets.get("profit_factor", 1.8)
    dd_t = targets.get("max_drawdown",  0.10)

    badly_off = (wr < wr_t * 0.8) or (pf < 1.0) or (dd is not None and dd > dd_t * 1.5)
    on_target = (wr >= wr_t) and (pf >= pf_t) and (dd is not None and dd <= dd_t)

    if badly_off:
        return "conservative"
    if on_target:
        return "aggressive"
    return "adaptive"


def _pick_next_concept(gen: int) -> list[str]:
    """Return the full concept list from config, highlighting the one to try this gen."""
    concepts = cfg("evolution", "concepts_to_try", default=[])
    if not concepts:
        return ["(no concepts configured — use free choice)"]
    return concepts


def _format_concepts(concepts: list[str], gen: int) -> str:
    """Format concept list; mark the suggested one for this generation."""
    if not concepts or concepts == ["(no concepts configured — use free choice)"]:
        return "  (free choice — use your judgement)"
    lines = []
    suggested_idx = (gen - 1) % len(concepts)
    for i, c in enumerate(concepts):
        marker = "  ← SUGGESTED for this generation" if i == suggested_idx else ""
        lines.append(f"  - {c}{marker}")
    return "\n".join(lines)


def _trim_perf(perf: dict, max_chars: int = 4000) -> str:
    """Prioritize complete records. Core metrics and repair context are mandatory."""
    metrics = perf.get("metrics", {})
    slim = {
        "total_closed": perf.get("total_closed", 0),
        "total_open": perf.get("total_open", 0),
        "consecutive_losses": perf.get("consecutive_losses", 0),
        "evaluation_since": perf.get("evaluation_since"),
        "units": {"money": "stake_currency", "ratios": "decimal",
                  "pct": "percent_of_trade_stake", "dates": "UTC"},
        "metrics": {key: metrics.get(key) for key in (
            "metric_version", "initial_capital", "drawdown_basis", "risk_basis",
            "risk_samples", "risk_interval_minutes", "risk_includes_current_open_pnl",
            "win_rate", "profit_factor", "profit_factor_no_losses",
            "sharpe", "sortino", "max_drawdown", "total_pnl", "gross_profit", "gross_loss",
            "expectancy", "expectancy_abs", "avg_win", "avg_loss", "long_wr", "short_wr")},
        "open_pnl": perf.get("open_pnl"),
        "open_profit_available": perf.get("open_profit_available", False),
        "carryover_open": perf.get("carryover_open", 0),
        "carryover_closed_pnl": perf.get("carryover_closed_pnl", 0),
        "details_omitted": [],
    }
    if "ft_error_context" in perf:
        slim["ft_error_context"] = perf["ft_error_context"]

    def serialize():
        return json.dumps(slim, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    # Reserve room for omission notices before adding optional details.
    detail_budget = max_chars - 180
    pair_stats = metrics.get("pair_stats", {})
    worst = sorted(pair_stats.items(),
                   key=lambda item: item[1].get("total_pnl", item[1].get("total_pct", 0)))[:5]
    sections = {
        "worst_5_pairs": dict(worst),
        "exit_reasons": metrics.get("exit_reasons", {}),
        "enter_tags": metrics.get("enter_tags", {}),
        "duration": metrics.get("duration", {}),
        "funding_total": metrics.get("funding_total", 0),
        "patterns": perf.get("patterns", {}),
    }
    for key, value in sections.items():
        slim[key] = value
        if len(serialize()) > detail_budget:
            del slim[key]
            slim["details_omitted"].append(key)

    limit = cfg("llm", "trade_history_count", default=20)
    include = cfg("llm", "include_trade_history", default=True)
    trades = perf.get("recent", [])[-limit:] if include and limit > 0 else []
    slim["trades"] = []
    for trade in reversed(trades):
        entry = {
            "id": trade.get("id"), "pair": trade.get("pair"), "open": trade.get("open"),
            "dir": "short" if trade.get("is_short") else "long", "lev": trade.get("leverage"),
            "pct": trade.get("profit_pct"), "abs": trade.get("profit_abs"),
            "dur_min": trade.get("duration_min"), "entry": trade.get("enter_tag"),
            "exit": trade.get("exit_reason"), "sl_pct": trade.get("stop_loss_pct"),
            "open_date": trade.get("open_date_utc", trade.get("open_date")),
            "close_date": trade.get("close_date_utc", trade.get("close_date")),
        }
        slim["trades"].insert(0, entry)
        if len(serialize()) > detail_budget:
            slim["trades"].pop(0)
            break
    slim["trades_omitted"] = len(perf.get("recent", [])) - len(slim["trades"])
    result = serialize()
    if len(result) > max_chars:
        append_log("WARNING", "LLM performance summary exceeds budget to preserve core metrics and error context")
    return result


def _trim_history(history: str, max_chars: int = 1500) -> str:
    if not history:
        return "No previous evolutions."
    selected = []
    for line in reversed(history.strip().splitlines()[-20:]):
        if len("\n".join([line, *selected])) > max_chars:
            break
        selected.insert(0, line)
    return "\n".join(selected) or "History entry exceeds the summary budget."


# ══════════════════════════════════════════════════════════════
# Main class
# ══════════════════════════════════════════════════════════════

class LLMImprover:

    def improve(
        self,
        code:    str,
        perf:    dict,
        gen:     int,
        reason:  str,
        history: str,
    ) -> Optional[str]:

        targets  = cfg("optimization", "targets", default={})
        sname    = cfg("freqtrade", "strategy_name", default="AutoEvolveStrategy")
        provider = cfg("llm", "provider", default="anthropic")

        trimmed_perf    = _trim_perf(perf)
        trimmed_history = _trim_history(history)
        mode            = _select_mode(perf, trimmed_history)
        concepts        = _pick_next_concept(gen)
        concepts_fmt    = _format_concepts(concepts, gen)

        append_log("INFO",
            f"[improver {IMPROVER_VERSION}] provider={provider} gen={gen} "
            f"mode={mode} reason={reason}")

        # ── Step 1: Analysis ──────────────────────────────────
        analysis = self._step1_analyse(
            provider, trimmed_perf, trimmed_history,
            mode, concepts_fmt,
        )

        if not analysis:
            append_log("WARNING",
                "Analysis step failed — falling back to direct code generation")
            analysis = {
                "chosen_concept":       concepts[gen % len(concepts)] if concepts else "free choice",
                "implementation_plan":  "Improve based on the performance data",
                "expected_impact":      "Improve primary weak metric",
                "risk":                 "Unknown",
            }
        else:
            append_log("INFO",
                f"Analysis: concept={analysis.get('chosen_concept')} | "
                f"weakness={str(analysis.get('primary_weakness') or '?')[:80]}")

        # ── Step 2: Code ─────────────────────────────────────
        # Extra imports allowed by the user in config
        extra_imports_list = cfg("llm", "extra_allowed_imports", default=[]) or []
        if isinstance(extra_imports_list, list) and extra_imports_list:
            extra_imports_str = ", ".join(extra_imports_list)
        else:
            extra_imports_str = "none beyond the above"

        code_system = _CODE_SYSTEM.format(
            strategy_name  = sname,
            gen            = gen,
            reason         = reason,
            extra_imports  = extra_imports_str,
            pf = targets.get("profit_factor", 1.8),
            sh = targets.get("sharpe_ratio",  1.5),
            wr = targets.get("win_rate",      0.52),
            dd = targets.get("max_drawdown",  0.10),
        )
        code_user = _CODE_USER.format(
            chosen_concept      = analysis.get("chosen_concept", ""),
            implementation_plan = analysis.get("implementation_plan", ""),
            expected_impact     = analysis.get("expected_impact", ""),
            risk                = analysis.get("risk", ""),
            code                = code,
            perf                = trimmed_perf,
        )

        prompt_chars = len(code_system) + len(code_user)
        # Keep the strategy intact. The estimate is only a local budget check.
        max_tokens_budget = cfg("llm", "max_prompt_tokens", default=50000)
        estimated_tokens = (prompt_chars + 3) // 4
        if estimated_tokens > max_tokens_budget:
            append_log("ERROR",
                f"Complete strategy prompt is ~{estimated_tokens} tokens, above "
                f"llm.max_prompt_tokens={max_tokens_budget}. Increase the budget "
                "to send the complete strategy.")
            return None
        append_log("INFO", f"Code prompt chars={prompt_chars} (~{estimated_tokens} tokens)")

        original_code_user = code_user
        retry_extra = max(0, min(prompt_chars // 10, max_tokens_budget * 4 - prompt_chars))
        feedback_budget = min(600, max(0, retry_extra - 120))
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                raw = self._call(provider, code_system, code_user)
                if raw:
                    cleaned = self._sanitize(self._strip_fences(raw))
                    if self._validate(cleaned, sname):
                        # Store model info for checkpoint metadata
                        _used_model = getattr(self, "_last_actual_model", None)
                        try:
                            _cfg_model = cfg("llm", provider, default={}).get("model", "")
                        except Exception:
                            pass
                        self.last_used_model    = _used_model or _cfg_model or "unknown"
                        self.last_used_provider = provider
                        append_log("INFO",
                            f"LLM success gen={gen} attempt={attempt+1} "
                            f"chars={len(cleaned)}")
                        return cleaned
                    feedback = ("\nPrevious response was rejected by the validator: "
                                + self._validation_error[:feedback_budget]
                                + "\nReturn a corrected complete standalone strategy.")
                    code_user = original_code_user + feedback[:retry_extra]
                    msg = (f"Validation failed attempt {attempt+1}; "
                           "see the preceding validator warning for the cause")
                    logger.warning(msg); append_log("WARNING", msg)
            except Exception as e:
                err = str(e)
                is_rl = "429" in err or "rate" in err.lower() or "too many" in err.lower()
                wait  = (60 if is_rl else 15) * (attempt + 1)
                msg   = (f"LLM error attempt {attempt+1}/{max_attempts} "
                         f"(wait {wait}s): "
                         + ("Rate limited" if is_rl else err[:200]))
                logger.error(msg); append_log("ERROR", msg)
                if attempt < max_attempts - 1:
                    time.sleep(wait)

        append_log("ERROR", f"All LLM attempts failed for gen {gen}")
        return None

    # ── Step 1 ────────────────────────────────────────────────
    def _step1_analyse(
        self,
        provider:     str,
        trimmed_perf: str,
        history:      str,
        mode:         str,
        concepts_fmt: str,
    ) -> Optional[dict]:
        system = _ANALYSE_SYSTEM.format(concepts=concepts_fmt)
        user   = _ANALYSE_USER.format(
            perf         = trimmed_perf,
            history      = history,
            mode         = mode,
            mode_guidance = _MODE_GUIDANCE.get(mode, ""),
        )
        try:
            raw = self._call(provider, system, user)
            if not raw:
                return None
            # Strip any accidental markdown fences
            raw = re.sub(r"```(?:json)?\n?", "", raw)
            raw = re.sub(r"```\s*$",         "", raw, flags=re.MULTILINE).strip()
            # Extract JSON even if wrapped in extra prose
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                analysis = json.loads(m.group(0))
                required = ("chosen_concept", "implementation_plan", "expected_impact", "risk")
                if not isinstance(analysis, dict) or any(
                        not isinstance(analysis.get(key), str) or not analysis[key].strip() for key in required):
                    return None
                return analysis
        except Exception as e:
            logger.debug(f"Analysis step exception: {e}")
        return None

    # ── HTTP call (shared) ────────────────────────────────────
    def _call(self, provider: str, system: str, user: str) -> str:
        # ── Gather config params for logging ─────────────────────
        c = cfg("llm", provider, default={})
        log_params = {
            "prompt_chars": len(system) + len(user),
            "estimated_prompt_tokens": (len(system) + len(user) + 3) // 4,
            "model":       c.get("model", "?"),
            "max_tokens":  c.get("max_tokens", "?"),
            "temperature": c.get("temperature", "n/a" if provider in ("anthropic", "ollama") else 0.6),
            "timeout":     cfg("llm", "timeout", default=600),
        }
        if provider == "openrouter":
            log_params["allow_fallbacks"]      = c.get("allow_fallbacks", True)
            log_params["max_price_prompt"]      = c.get("max_price_prompt", 0.10)
            log_params["max_price_completion"]  = c.get("max_price_completion", 0.40)
            log_params["sort"]                  = c.get("sort", "price")

        _llm_log("REQUEST", provider, log_params,
                 f"--- SYSTEM ---\n{system}\n--- USER ---\n{user}")

        t0 = time.time()
        if provider == "anthropic":
            response = self._anthropic(system, user)
        elif provider == "ollama":
            response = self._ollama(system, user)
        else:
            # Any other name treated as OpenAI-compatible REST
            response = self._openai_compat(provider, system, user)

        elapsed = round(time.time() - t0, 1)
        # Try to read model actually used from response (openrouter may route elsewhere)
        actual_model = getattr(self, "_last_actual_model", None)
        resp_params = {"elapsed_sec": elapsed, "chars": len(response)}
        if actual_model and actual_model != c.get("model"):
            resp_params["actual_model_used"] = actual_model   # OpenRouter routed elsewhere
        _llm_log("RESPONSE", provider, resp_params, response)
        return response

    def _anthropic(self, system: str, user: str) -> str:
        try:
            import anthropic as _ant
        except ImportError:
            raise ImportError("pip install anthropic")
        c   = cfg("llm", "anthropic", default={})
        key = c.get("api_key", "") or os.environ.get(c.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        client = _ant.Anthropic(api_key=key)
        resp = client.messages.create(
            model      = c.get("model", "claude-opus-4-6"),
            max_tokens = c.get("max_tokens", 8192),
            system     = system,
            messages   = [{"role": "user", "content": user}],
        )
        return resp.content[0].text

    def _openai_compat(self, provider: str, system: str, user: str) -> str:
        try:
            import requests as _req
        except ImportError:
            raise ImportError("pip install requests")

        c        = cfg("llm", provider, default={})
        key      = c.get("api_key", "") or os.environ.get(c.get("api_key_env", ""), "")
        base_url = c.get("base_url", "https://api.openai.com/v1").rstrip("/")
        model    = c.get("model", "gpt-4o")
        max_tok  = c.get("max_tokens", 16384)
        timeout  = cfg("llm", "timeout", default=600)
        temp     = c.get("temperature", 0.6)

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type":  "application/json",
        }
        if provider == "openrouter":
            headers["HTTP-Referer"] = c.get("site_url", "")
            headers["X-Title"]      = c.get("site_name", "AutoEvolve")

        payload = {
            "model":       model,
            "max_tokens":  max_tok,
            "temperature": temp,
            "messages":    [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        }

        # Provider routing block — OpenRouter-specific syntax.
        # Other providers (chutes, openai, etc.) reject unknown top-level keys.
        if provider == "openrouter":
            allow_fallbacks = c.get("allow_fallbacks", True)
            price_prompt    = c.get("max_price_prompt",     0.10)
            price_compl     = c.get("max_price_completion", 0.40)
            sort_by         = c.get("sort", "price")
            payload["provider"] = {
                "allow_fallbacks": allow_fallbacks,
                "max_price": {
                    "prompt":     price_prompt,
                    "completion": price_compl,
                },
                "sort": sort_by,
            }

        key_hint = ("*" + key[-6:]) if len(key) > 6 else "(empty)"
        append_log("INFO",
            f"LLM HTTP POST {base_url}/chat/completions "
            f"model={model} key={key_hint}")

        r = _req.post(
            f"{base_url}/chat/completions",
            headers=headers, json=payload, timeout=timeout,
        )

        if r.status_code != 200:
            body = r.text[:500]
            append_log("ERROR", f"LLM HTTP {r.status_code} from {provider}: {body}")
            if r.status_code == 429:
                raise Exception(f"429 rate limited: {body}")
            if r.status_code == 401:
                raise Exception(f"401 unauthorized — check api_key in config.yaml: {body}")
            raise Exception(f"HTTP {r.status_code}: {body}")

        data  = r.json()
        if data["choices"][0].get("finish_reason") == "length":
            raise ValueError("LLM output reached the token limit; increase provider max_tokens")
        text  = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        # Capture the model actually used (OpenRouter may route to a different model)
        actual_model = data.get("model", model)
        self._last_actual_model = actual_model   # expose for RESPONSE log in _call
        routed_note = f" (routed → {actual_model})" if actual_model != model else ""
        append_log("INFO",
            f"LLM OK: in={usage.get('prompt_tokens','?')} "
            f"out={usage.get('completion_tokens','?')} tokens{routed_note}")
        return text

    def _ollama(self, system: str, user: str) -> str:
        try:
            import requests as _req
        except ImportError:
            raise ImportError("pip install requests")
        c = cfg("llm", "ollama", default={})
        payload = {
            "model":   c.get("model", "codellama:34b"),
            "prompt":  f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]",
            "stream":  False,
            "options": {"num_predict": c.get("max_tokens", 8192)},
        }
        r = _req.post(
            f"{c.get('base_url', 'http://localhost:11434')}/api/generate",
            json=payload, timeout=cfg("llm", "timeout", default=600),
        )
        r.raise_for_status()
        return r.json().get("response", "")

    # ── Post-processing ───────────────────────────────────────
    def _strip_fences(self, raw: str) -> str:
        raw = re.sub(r"```(?:python)?\n?", "", raw)
        raw = re.sub(r"```\s*$", "", raw, flags=re.MULTILINE)
        return raw.strip()

    def _sanitize(self, code: str) -> str:
        """Normalize line endings while preserving Python literals and imports."""
        return code.replace("\r\n", "\n").replace("\r", "\n")

    def _validate(self, code: str, sname: str) -> bool:
        self._validation_error = ""
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                tree = ast.parse(code)
                compile(tree, "<llm_output>", "exec")
            classes = [node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == sname]
            if len(classes) != 1:
                raise ValueError(f"Expected one top-level class {sname}")
            strategy = classes[0]
            # Standalone output must extend FreqTrade's IStrategy directly.
            bases = {"IStrategy"}
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "freqtrade.strategy":
                    bases.update(alias.asname or alias.name for alias in node.names
                                 if alias.name == "IStrategy")
            if not any((isinstance(base, ast.Name) and base.id in bases)
                       or (isinstance(base, ast.Attribute) and base.attr == "IStrategy")
                       for base in strategy.bases):
                raise ValueError("Strategy must directly inherit FreqTrade IStrategy")
            methods = {node.name: node for node in strategy.body if isinstance(node, ast.FunctionDef)}
            for method in ("populate_indicators", "populate_entry_trend", "populate_exit_trend"):
                if method not in methods:
                    raise ValueError(f"Missing strategy method {method}")
                names = [arg.arg for arg in methods[method].args.posonlyargs + methods[method].args.args]
                if names[:3] != ["self", "dataframe", "metadata"]:
                    raise ValueError(f"Invalid signature for {method}")
            attributes = {}
            for node in strategy.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            attributes[target.id] = node.value
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    attributes[node.target.id] = node.value
            for key, expected in (("INTERFACE_VERSION", 3), ("can_short", True)):
                value = attributes.get(key)
                if (not isinstance(value, ast.Constant) or type(value.value) is not type(expected)
                        or value.value != expected):
                    raise ValueError(f"Required strategy setting {key} = {expected}")
        except Exception as exc:
            self._validation_error = str(exc)
            logger.warning(f"LLM validation failed: {exc}")
            return False
        return self._runtime_validate(code, sname)

    def _runtime_validate(self, code: str, sname: str) -> bool:
        """Import and instantiate in FreqTrade's interpreter, outside the trading process."""
        directory = STATE_DIR / "validation"
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=directory) as folder:
                strategy = Path(folder) / "candidate.py"
                strategy.write_text(code, encoding="utf-8")
                config = read_ft_config()
                minimal = {key: config[key] for key in ("stake_currency", "timeframe", "trading_mode", "dry_run") if key in config}
                minimal["exchange"] = {"name": config.get("exchange", {}).get("name", "")}
                config_path = Path(folder) / "config.json"
                config_path.write_text(json.dumps(minimal), encoding="utf-8")
                result = subprocess.run(
                    [str(ft_python()), "-I", "-B", str(BASE_DIR / "autoevolve" / "validate_strategy.py"),
                     str(strategy), sname, str(config_path)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
                    cwd=BASE_DIR,
                )
                if result.returncode:
                    raise ValueError((result.stderr or result.stdout)[-1200:])
                for line in result.stdout.splitlines():
                    if line.startswith("AUTOEVOLVE_VALIDATED:"):
                        self.last_validated_timeframe = json.loads(line.split(":", 1)[1])["timeframe"]
            return True
        except Exception as exc:
            self._validation_error = f"FreqTrade load validation failed: {str(exc)[-500:]}"
            append_log("WARNING", self._validation_error)
            return False
