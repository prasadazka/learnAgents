"""Project 3 — NSE Live Day Trading Coach.

PROBLEM
-------
You're a Hyderabad-based retail trader with ₹5 lakh of paper-trading
capital and a "balanced" risk appetite. You hold (or want to enter)
positions in 4 NSE stocks with Hyderabad ties — INFY (large dev centre),
APOLLOHOSP (HQ in Hyderabad), HDFCBANK (because no Indian portfolio
is complete without it), DRREDDY (HQ in Hyderabad, pharma giant).

You don't have time to babysit charts all day. You want an AI coach
that runs THREE live sessions during the trading day:

  1. **MARKET OPEN (9:15 AM)** — pull quotes, fundamentals, news on
     each name; give an opening BUY/HOLD/SELL view and first sizes.
  2. **MID-DAY (12:00 PM)** — you feed in the morning's moves
     (e.g. "INFY +1.5%, HDFCBANK -0.6%"); the coach re-reads news
     and refreshes its view.
  3. **CLOSE (3:15 PM)** — a tight closing summary with concrete
     stop-loss levels per name.

After close, you want a STRICT JSON action plan you can paste into your
broker's order template tomorrow: action per stock, INR sizing, stop-loss
percent, and one-sentence rationale. The biggest open risk for the next
session should be called out separately.

Two operational headaches:
  * The Moneycontrol RSS that feeds news sentiment is rate-limited and
    flakes ~30% of the time. You can't have the agent crash mid-session.
  * You don't want a wall of JSON streaming at you during the day.
    Natural-language reasoning during sessions, JSON only at the end.

SETUP
-----
  * Capital ₹500,000, risk tolerance: balanced
  * Portfolio: INFY, APOLLOHOSP, HDFCBANK, DRREDDY
  * Four stub tools: get_quote, get_fundamentals (Pydantic args),
    get_user_portfolio (reads ToolRuntime.context),
    check_news_sentiment (flaky).

HINTS
-----
  * The 3 sessions are 3 turns on ONE thread_id. The checkpointer
    lets session 2 know what session 1 decided, so the coach doesn't
    re-fetch fundamentals it already has — it just refreshes quote
    and news. That's the whole point of multi-turn memory.
  * For session 1, force a thorough sweep: include a SystemMessage
    telling the agent to call get_user_portfolio FIRST (so it sizes
    against your real capital), then quote + sentiment + fundamentals
    for every stock. The flaky news call goes through the retry
    middleware automatically.
  * Sessions 2 and 3 don't need the SystemMessage again — the
    checkpointer keeps it in state.
  * Pre-market: model.batch is the right tool for 4 parallel one-line
    analyst takes. Fast, cheap, no agent overhead.
  * Structured close: don't put response_format on the agent — that
    would force JSON during the conversation too. Instead, run
    model.with_structured_output(EndOfDayReport) AFTER the chat,
    over the transcript. The schema's `Literal[BUY/ADD/HOLD/TRIM/SELL/STOP]`
    closes the action set; `Field(ge=0.0, le=20.0)` keeps stop-loss
    percentages sane; `min_length=4, max_length=4` guarantees one
    action per stock.
  * Streaming surface: stream_events(version="v3") +
    interleave("messages", "tool_calls"). It's what makes the experience
    feel like a live ticker, not a batch script.

EXPECTED OUTPUT
---------------
  1. 📊 Pre-market: 4 parallel analyst takes (model.batch).
  2. 🏛️  Session 1 (Open): live tool markers + opening recommendations.
     Watch for ⚠️  retry markers when the news feed flakes.
  3. ☀️  Session 2 (Mid-day): you feed deltas, the coach re-reasons.
  4. 🔔 Session 3 (Close): tight summary with stop-loss levels.
  5. 📒 Final structured EndOfDayReport JSON: action per stock, sizing,
     stop-loss percent, top conviction, biggest open risk for tomorrow.

Run:  python projects/01_langchain_basics/03_nse_day_trading_coach.py

(Phase 1 primitives touched: create_agent + checkpointer + @tool +
init_chat_model, multi-turn dict + class messages, 4 tool patterns +
@wrap_tool_call middleware, model.batch + model.with_structured_output,
and stream_events(v3) + interleave. Nothing from Phase 2+.)
"""

import asyncio
import random
from dataclasses import dataclass
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
random.seed(11)


# =========================================================================
# 1. The portfolio — Hyderabad-rooted + NSE blue chips
# =========================================================================
PORTFOLIO = ["INFY", "APOLLOHOSP", "HDFCBANK", "DRREDDY"]


# =========================================================================
# 2. Per-user context (typed, hidden from the model)
# =========================================================================
@dataclass
class UserContext:
    user_id:           str
    total_capital_inr: int
    risk_tolerance:    Literal["conservative", "balanced", "aggressive"]


# =========================================================================
# 3. Tools — 5 patterns
# =========================================================================

# --- Pattern A: simple @tool returning a string ---------------------------
@tool
def get_quote(symbol: str) -> str:
    """Get the latest LTP and intraday open for an NSE-listed stock."""
    quotes = {
        "INFY":       "INFY        LTP ₹1,721.30 · open ₹1,712.00 · vol 8.3M",
        "APOLLOHOSP": "APOLLOHOSP  LTP ₹6,485.40 · open ₹6,510.00 · vol 0.4M",
        "HDFCBANK":   "HDFCBANK    LTP ₹1,672.85 · open ₹1,665.00 · vol 12.1M",
        "DRREDDY":    "DRREDDY     LTP ₹6,128.50 · open ₹6,090.00 · vol 0.6M",
    }
    return quotes.get(symbol, f"No quote for {symbol!r}.")


# --- Pattern B: Pydantic args_schema, dict return -------------------------
class FundamentalsQuery(BaseModel):
    symbol: str = Field(description="NSE symbol like 'INFY', 'DRREDDY'.")
    period: Literal["latest_quarter", "trailing_12m"] = Field(
        default="latest_quarter",
        description="Reporting window for the fundamentals.",
    )


@tool(args_schema=FundamentalsQuery)
def get_fundamentals(symbol: str, period: str = "latest_quarter") -> dict:
    """Get headline fundamentals (PE, EPS growth, market cap) for an NSE stock."""
    table = {
        "INFY":       {"pe": 24.6, "eps_growth_yoy_pct": 4.1,  "mcap_cr": 715_300},
        "APOLLOHOSP": {"pe": 71.2, "eps_growth_yoy_pct": 18.5, "mcap_cr":  93_400},
        "HDFCBANK":   {"pe": 18.9, "eps_growth_yoy_pct": 6.3,  "mcap_cr": 1_280_000},
        "DRREDDY":    {"pe": 19.4, "eps_growth_yoy_pct": 9.0,  "mcap_cr":  102_000},
    }
    return {"symbol": symbol, "period": period, **table.get(symbol, {})}


# --- Pattern C: ToolRuntime.context for per-user portfolio info -----------
@tool
def get_user_portfolio(runtime: ToolRuntime) -> str:
    """Return the user's total capital and risk tolerance.
    Call this once at the start of every session to size positions correctly."""
    c = runtime.context
    return (
        f"User {c.user_id}: total_capital_inr={c.total_capital_inr:,}, "
        f"risk_tolerance={c.risk_tolerance}"
    )


# --- Pattern D: sync @tool with simulated transient failures -------------
@tool
def check_news_sentiment(symbol: str) -> str:
    """News sentiment (BULL/BEAR/MIXED/QUIET) for an NSE-listed stock in the last 24 h.

    Args:
        symbol: NSE ticker like 'INFY'.
    """
    if random.random() < 0.3:
        raise ConnectionError("Moneycontrol RSS rate-limited")
    feed = {
        "INFY":       "BULL · upgraded by Morgan Stanley; large-deal pipeline rumor.",
        "APOLLOHOSP": "MIXED · Q3 beat but margin compression flagged.",
        "HDFCBANK":   "BULL · NIM stabilising, retail loan growth accelerating.",
        "DRREDDY":    "BEAR · USFDA Form-483 at Bachupally facility, 5 observations.",
    }
    return feed.get(symbol, "QUIET")


# =========================================================================
# 4. Middleware: retry transient errors
# =========================================================================
@wrap_tool_call
def retry_transient_errors(request, handler):
    """Retry up to 3 times on ConnectionError; on permanent failure return
    a polite ToolMessage so the agent can keep going."""
    last_err = None
    for attempt in range(1, 4):
        try:
            return handler(request)
        except ConnectionError as e:
            last_err = e
            print(f"\n  ⚠️  retry {attempt}/3: {e}")
    return ToolMessage(
        content=f"News feed unavailable after 3 retries: {last_err}",
        tool_call_id=request.tool_call["id"],
    )


# =========================================================================
# 5. Build the coach agent (Phase 1 surface only)
# =========================================================================
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

agent = create_agent(
    model=model,
    tools=[
        get_quote,
        get_fundamentals,
        get_user_portfolio,
        check_news_sentiment,
    ],
    middleware=[retry_transient_errors],
    checkpointer=InMemorySaver(),
)

# Steering instructions — lives in state thanks to the checkpointer.
SYSTEM_PROMPT = SystemMessage(
    "You are an NSE day-trading coach for a Hyderabad-based retail trader. "
    "Always call get_user_portfolio first. Then for each stock that needs a "
    "view, call get_quote and check_news_sentiment; call get_fundamentals "
    "only on the first session. Suggest concrete actions (BUY/HOLD/SELL/TRIM) "
    "with one-line reasons. Sizing must respect capital and risk_tolerance."
)


# =========================================================================
# 6. Final structured-output schema
# =========================================================================
class TradeAction(BaseModel):
    symbol:           str
    action:           Literal["BUY", "ADD", "HOLD", "TRIM", "SELL", "STOP"]
    quantity_inr:     int = Field(
        ge=0,
        description="Position size in INR — 0 for HOLD/STOP.",
    )
    stop_loss_pct:    float = Field(
        ge=0.0, le=20.0,
        description="Suggested stop-loss as percent below entry.",
    )
    rationale:        str = Field(description="One short sentence.")


class EndOfDayReport(BaseModel):
    session_count:    int = Field(ge=3, le=3,
                                  description="Number of sessions covered (3).")
    market_summary:   str = Field(description="One-paragraph day overview.")
    actions:          list[TradeAction] = Field(
        description="One TradeAction per stock in the portfolio (4 total).",
        min_length=4, max_length=4,
    )
    top_conviction:   str = Field(description="Symbol with strongest conviction.")
    biggest_risk:     str = Field(description="The biggest open risk to watch tomorrow.")


# =========================================================================
# 7. Streaming-first turn helper — IS the experience
# =========================================================================
def stream_session(label: str, query: str, config: dict, user: UserContext,
                   include_system: bool = False) -> None:
    """Drive one trading session live. Tool calls and reasoning tokens
    interleave in real time via stream_events.interleave."""
    print(f"\n┌── {label} ───────────────────────────────────────")
    print(f"│ USER: {query}")
    print(f"└──────────────────────────────────────────────────")

    messages: list = []
    if include_system:
        messages.append(SYSTEM_PROMPT)
    messages.append({"role": "user", "content": query})

    stream = agent.stream_events(
        {"messages": messages},
        config=config,
        context=user,
        version="v3",
    )

    print("COACH: ", end="", flush=True)
    seen_tools: set = set()
    for name, item in stream.interleave("messages", "tool_calls"):
        if name == "tool_calls":
            tc_id = getattr(item, "tool_call_id", None) or id(item)
            if tc_id not in seen_tools:
                seen_tools.add(tc_id)
                print(f"\n  🔧 {item.tool_name}(...)", end="", flush=True)
        elif name == "messages":
            for delta in item.text:
                print(delta, end="", flush=True)
    print()


# =========================================================================
# 8. Pre-flight model.batch — parallel one-line analyst views
# =========================================================================
def analyst_takes() -> None:
    print("\n┌── PRE-MARKET ANALYST TAKES ──────────────────────")
    print("│ model.batch — 4 parallel one-liners on the portfolio")
    print("└──────────────────────────────────────────────────")
    prompts = [
        f"In ONE sentence, give a pre-market analyst take on {sym} for an "
        f"NSE intraday session on a normal day. No quotes, just the sentence."
        for sym in PORTFOLIO
    ]
    answers = model.batch(prompts)
    for sym, ans in zip(PORTFOLIO, answers):
        print(f"  📊 {sym:11s} → {ans.content.strip()}")


# =========================================================================
# 9. Async-tool bonus
# =========================================================================
@tool
async def get_rsi_14(symbol: str) -> str:
    """Async — fetch the 14-period RSI for an NSE stock from the chart server."""
    await asyncio.sleep(0.05)
    rsi = {"INFY": "RSI(14) = 58 (neutral)",
           "APOLLOHOSP": "RSI(14) = 72 (overbought)",
           "HDFCBANK": "RSI(14) = 51 (neutral)",
           "DRREDDY": "RSI(14) = 38 (mildly oversold)"}
    return rsi.get(symbol, "no data")


async def async_tool_side_demo() -> None:
    print("\n┌── BONUS ─────────────────────────────────────────")
    print("│ Async @tool side demo: get_rsi_14")
    print("└──────────────────────────────────────────────────")
    bonus = create_agent(model=model, tools=[get_rsi_14])
    result = await bonus.ainvoke({
        "messages": [{"role": "user",
                      "content": "Call get_rsi_14 for INFY, APOLLOHOSP, HDFCBANK, "
                                 "and DRREDDY, then report each."}]
    })
    print(result["messages"][-1].content)


# =========================================================================
# 10. Main — three streamed sessions plus structured close
# =========================================================================
def main() -> None:
    user = UserContext(
        user_id="u_h1",
        total_capital_inr=500_000,        # ₹5 lakh paper trading capital
        risk_tolerance="balanced",
    )
    config = {"configurable": {"thread_id": "nse-2026-02-12"}}

    # Pre-market parallel takes
    analyst_takes()

    # --- Session 1: market open (9:15 AM) ------------------------------
    stream_session(
        "🏛️  SESSION 1 — MARKET OPEN (9:15 IST)",
        f"Market just opened. Read my portfolio context and give me an "
        f"opening view + first actions on these 4 stocks: "
        f"{', '.join(PORTFOLIO)}.",
        config, user,
        include_system=True,
    )

    # --- Session 2: mid-day (12:00 PM) ---------------------------------
    stream_session(
        "☀️  SESSION 2 — MID-DAY (12:00 IST)",
        "Three hours in. Mid-day update: NIFTY is flat, but INFY moved "
        "+1.5%, HDFCBANK dipped -0.6%, DRREDDY popped +0.9% on no news. "
        "Refresh quotes + news sentiment and update your view.",
        config, user,
    )

    # --- Session 3: close (3:15 PM) ------------------------------------
    stream_session(
        "🔔 SESSION 3 — MARKET CLOSE (3:15 IST)",
        "Final 15 minutes. Give me a tight closing summary across all 4 "
        "stocks: where to add, where to trim, where to hold overnight, "
        "and one stop-loss level per name.",
        config, user,
    )

    # --- Structured extraction over the full thread --------------------
    print("\n┌── STRUCTURED CLOSE ──────────────────────────────")
    print("│ model.with_structured_output(EndOfDayReport)")
    print("└──────────────────────────────────────────────────")

    final = agent.invoke(
        {"messages": [{"role": "user", "content": "Tight 2-sentence wrap-up of the day."}]},
        config=config,
        context=user,
    )
    transcript = "\n".join(
        f"{m.type.upper()}: {m.content}"
        for m in final["messages"]
        if getattr(m, "content", None)
    )
    extractor = model.with_structured_output(EndOfDayReport)
    report: EndOfDayReport = extractor.invoke(
        "Extract a strict EndOfDayReport from this day-trading coach session. "
        "The 'actions' list MUST contain exactly one TradeAction per stock in "
        f"the portfolio: {', '.join(PORTFOLIO)}.\n\n" + transcript
    )

    print("\n📒 END OF DAY REPORT (structured)\n")
    print(report.model_dump_json(indent=2))

    # --- Bonus async-tool pattern -------------------------------------
    asyncio.run(async_tool_side_demo())


main()
