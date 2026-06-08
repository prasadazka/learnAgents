"""Project 1 — Tirupati Pilgrimage Trip Planner.

PROBLEM
-------
You're building a chat agent for an Andhra Pradesh user planning a short
Tirupati pilgrimage. The user wants an assistant that:

  1. Knows them — home city, diet preference, max nightly budget.
  2. Books their train ticket and finds a homestay within budget.
  3. Fetches the day's Tirumala temple darshan timings.
  4. Lets them tweak the plan mid-conversation (e.g. "actually put
     darshan on day 2 morning, not day 1").
  5. Spits out a clean structured itinerary at the end they can paste
     into the family WhatsApp group.

The catch: the TTD darshan-timings API is flaky. Your agent must not
crash if it times out — retry, and if it still fails, say so politely
and keep going.

SETUP
-----
  * 2-day trip Vijayawada (BZA) → Tirupati (TPTY), starting 2026-02-14
  * User profile: lives in Vijayawada, vegetarian, ₹2,500/night max
  * Four stub tools available: get_user_profile, search_homestays,
    book_train_ticket, get_darshan_timings (this last one flakes ~30%)

HINTS
-----
  * Personalization first. Make sure the agent calls get_user_profile
    BEFORE recommending hotels — otherwise it'll suggest places outside
    the user's budget. ToolRuntime + a typed UserContext dataclass is
    the cleanest way to inject this without the model seeing it.
  * Wrap the flaky tool with retry middleware so a single TTD timeout
    doesn't tank the run. After 3 retries, fall back to a polite
    ToolMessage so the model can continue gracefully.
  * Multi-turn memory needs a checkpointer + a consistent thread_id
    across all turns. Use InMemorySaver for dev.
  * Don't try to make the chat itself JSON-shaped. Let the agent reply
    in natural language during the conversation; pull a typed Itinerary
    out at the END with model.with_structured_output over the chat
    transcript. That keeps the streaming experience readable.
  * Stream the conversation with stream_events(version="v3") +
    interleave("messages", "tool_calls") so the user can see tools
    firing while the reply types out.

EXPECTED OUTPUT
---------------
  1. Three streamed turns of conversation (plan → tweak → summary)
     with visible 🔧 tool markers and natural-language replies.
  2. ⚠️  retry markers when the TTD tool flakes.
  3. A final JSON Itinerary with bookings, homestay, darshan summary,
     and a 2-day plan.

Run:  python projects/01_langchain_basics/01_tirupati_planner.py

(Phase 1 primitives touched: create_agent + checkpointer + @tool +
init_chat_model, multi-turn dict + class messages, 4 tool patterns +
@wrap_tool_call middleware, model.with_structured_output, and
stream_events(v3) + interleave. Nothing from Phase 2+.)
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
random.seed(7)


# =========================================================================
# 1. Per-user context (typed, hidden from the model)
# =========================================================================
@dataclass
class UserContext:
    user_id:        str
    home_city:      str
    diet:           Literal["veg", "non_veg"]
    max_budget_inr: int


# =========================================================================
# 2. Tools — 4 different patterns (all sync so the agent + middleware
#    work synchronously with stream_events.interleave())
# =========================================================================

# --- Pattern A: ToolRuntime reads per-user context ------------------------
@tool
def get_user_profile(runtime: ToolRuntime) -> str:
    """Look up the current user's home city, dietary preference, and max budget.
    Call this before recommending hotels or food."""
    c = runtime.context
    return (
        f"User {c.user_id}: home_city={c.home_city}, "
        f"diet={c.diet}, max_budget_per_night_inr={c.max_budget_inr}"
    )


# --- Pattern B: Pydantic args_schema, dict return -------------------------
class HomestayQuery(BaseModel):
    city:          str = Field(description="Destination city (e.g. 'Tirupati').")
    max_price_inr: int = Field(description="Maximum nightly price in INR.")


@tool(args_schema=HomestayQuery)
def search_homestays(city: str, max_price_inr: int) -> dict:
    """Search homestays in a city under a per-night price cap."""
    catalog = {
        "Tirupati": [
            ("Sri Krishna Nivas", 1800),
            ("Tirumala Stay",     2400),
            ("Bhakti Lodge",      1200),
            ("Padmavathi Inn",    3200),
        ],
    }
    matches = [(n, p) for n, p in catalog.get(city, []) if p <= max_price_inr]
    return {
        "city": city,
        "results": [{"name": n, "price_inr": p} for n, p in matches],
    }


# --- Pattern C: Pydantic args_schema with Literal, dict return ------------
class TrainBooking(BaseModel):
    source_code:  str = Field(description="Source station code (e.g. 'BZA').")
    dest_code:    str = Field(description="Destination station code (e.g. 'TPTY').")
    travel_date:  str = Field(description="Travel date YYYY-MM-DD.")
    travel_class: Literal["1A", "2A", "3A", "SL", "CC"] = Field(default="3A")


@tool(args_schema=TrainBooking)
def book_train_ticket(source_code: str, dest_code: str, travel_date: str,
                      travel_class: str = "3A") -> dict:
    """Book an Indian Railways ticket between two stations."""
    pnr = f"PNR{abs(hash((source_code, dest_code, travel_date))) % 10**10:010d}"
    return {
        "pnr":    pnr,
        "route":  f"{source_code} -> {dest_code}",
        "date":   travel_date,
        "class":  travel_class,
        "status": "CONFIRMED",
    }


# --- Pattern D: sync @tool with simulated transient failures --------------
@tool
def get_darshan_timings(date: str) -> str:
    """Get Tirumala temple darshan slot timings on a given date.

    Args:
        date: Date in YYYY-MM-DD.
    """
    # Simulate a flaky API; the middleware below retries.
    if random.random() < 0.3:
        raise ConnectionError("TTD API timeout")
    return (
        f"Darshan on {date}: Suprabhatam 3:00 AM, Sarva Darshan "
        "8:00 AM - 11:00 PM. ₹300 ticket ~1 hour wait, free queue ~4 hours."
    )


# =========================================================================
# 3. Middleware: retry transient errors
# =========================================================================
@wrap_tool_call
def retry_transient_errors(request, handler):
    """Retry up to 3 times on ConnectionError; final failure returns a
    user-readable ToolMessage so the agent can keep going."""
    last_err = None
    for attempt in range(1, 4):
        try:
            return handler(request)
        except ConnectionError as e:
            last_err = e
            print(f"\n  ⚠️  retry {attempt}/3: {e}")
    return ToolMessage(
        content=f"TTD darshan timings unavailable after 3 retries: {last_err}",
        tool_call_id=request.tool_call["id"],
    )


# =========================================================================
# 4. Build the chat agent
#    No response_format here — we want NATURAL LANGUAGE during chat.
#    Structured extraction happens at the end via with_structured_output.
# =========================================================================
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

agent = create_agent(
    model=model,
    tools=[
        get_user_profile,
        search_homestays,
        book_train_ticket,
        get_darshan_timings,
    ],
    middleware=[retry_transient_errors],
    checkpointer=InMemorySaver(),         # multi-turn memory
)

# Steering instructions go as a SystemMessage at the top of turn 1.
# The checkpointer keeps the system message in state for subsequent turns.
SYSTEM_PROMPT = SystemMessage(
    "You are a Tirupati pilgrimage trip planner for Andhra Pradesh users. "
    "Always call get_user_profile first to learn the user's home city, "
    "diet, and max nightly budget. Then call the booking and darshan tools "
    "as needed. Reply in concise natural language."
)


# =========================================================================
# 5. Final structured-output schema — extracted from chat at the end
# =========================================================================
class Itinerary(BaseModel):
    bookings:        list[str] = Field(description="One line per confirmed booking.")
    homestay:        str       = Field(description="Selected homestay name + nightly price.")
    darshan_summary: str       = Field(description="When and how the user will do darshan.")
    daily_plan:      list[str] = Field(
        description="One short bullet per day of the trip, in order.",
        min_length=2, max_length=2,
    )


# =========================================================================
# 6. Drive a 3-turn conversation; stream tool calls + tokens live
# =========================================================================
def stream_one_turn(query: str, config: dict, user: UserContext,
                    include_system: bool = False) -> None:
    """Send one user turn; print 🔧 lines as tools fire and tokens as they arrive.

    On the first turn we prepend the SystemMessage so the agent has steering
    instructions. The checkpointer keeps it in state for later turns.
    """
    print(f"\n┌── USER ──────────────────────────────────────────")
    print(f"│ {query}")
    print(f"└──────────────────────────────────────────────────")

    messages: list = []
    if include_system:
        messages.append(SYSTEM_PROMPT)                              # class form
    messages.append({"role": "user", "content": query})             # dict form

    stream = agent.stream_events(
        {"messages": messages},
        config=config,
        context=user,
        version="v3",
    )

    print("AGENT: ", end="", flush=True)
    seen_tools: set[str] = set()
    for name, item in stream.interleave("messages", "tool_calls"):
        if name == "tool_calls":
            # interleave emits start + end events; dedupe by tool_call_id.
            tc_id = getattr(item, "tool_call_id", None) or id(item)
            if tc_id not in seen_tools:
                seen_tools.add(tc_id)
                print(f"\n  🔧 {item.tool_name}(...)", end="", flush=True)
        elif name == "messages":
            for delta in item.text:
                print(delta, end="", flush=True)
    print()


# =========================================================================
# 7. Standalone async-tool demo (the topic the chat agent doesn't show)
# =========================================================================
@tool
async def get_weather_forecast(city: str) -> str:
    """Get a 1-day weather forecast for a city (async)."""
    await asyncio.sleep(0.05)
    return {"Tirupati": "26°C, partly cloudy, 20% chance of rain"}.get(city, "unknown")


async def async_tool_side_demo() -> None:
    """A tiny bonus that proves the async-tool pattern works alongside the agent."""
    print("\n┌── BONUS ─────────────────────────────────────────")
    print("│ Async-tool side demo: get_weather_forecast")
    print("└──────────────────────────────────────────────────")
    bonus = create_agent(model=model, tools=[get_weather_forecast])
    result = await bonus.ainvoke({
        "messages": [{"role": "user", "content": "Weather in Tirupati tomorrow?"}]
    })
    print(result["messages"][-1].content)


# =========================================================================
# 8. Main entrypoint
# =========================================================================
def main() -> None:
    # Concrete user. The agent's get_user_profile tool reads this.
    user = UserContext(
        user_id="u_42",
        home_city="Vijayawada",
        diet="veg",
        max_budget_inr=2500,
    )
    # Same thread_id across all 3 turns -> the checkpointer remembers state.
    config = {"configurable": {"thread_id": "tirupati-plan-2026-feb"}}

    # --- Turn 1: open-ended planning request (carries the SystemMessage) -
    stream_one_turn(
        "Plan a 2-day pilgrimage from Vijayawada (BZA) to Tirupati (TPTY) "
        "starting 2026-02-14. Book the train in 3A, find a homestay under "
        "my nightly budget, and tell me the darshan timings.",
        config, user,
        include_system=True,
    )

    # --- Turn 2: clarification follow-up (system msg lives in state) -----
    stream_one_turn(
        "Quick clarification — please put darshan on day 2 morning, not day 1.",
        config, user,
    )

    # --- Turn 3: ask the agent to summarise; the returned messages contain
    #             the FULL conversation thanks to the checkpointer. -------
    print("\n┌── USER ──────────────────────────────────────────")
    print("│ Summarise the final plan for me.")
    print("└──────────────────────────────────────────────────")

    final = agent.invoke(
        {"messages": [{"role": "user", "content": "Summarise the final plan for me."}]},
        config=config,
        context=user,
    )
    print("AGENT:", final["messages"][-1].content)

    # --- Final extraction: hand the conversation to a structured-output
    #     model to produce a typed Itinerary. Uses only Phase 1 APIs:
    #     result["messages"] (Orientation) + model.with_structured_output
    #     (Structured Output note). -----------------------------------------
    print("\n┌── STRUCTURED EXTRACTION ─────────────────────────")
    print("│ model.with_structured_output(Itinerary) over chat history")
    print("└──────────────────────────────────────────────────")

    transcript = "\n".join(
        f"{m.type.upper()}: {m.content}"
        for m in final["messages"]
        if getattr(m, "content", None)
    )
    extractor = model.with_structured_output(Itinerary)
    plan: Itinerary = extractor.invoke(
        "Extract the final pilgrimage itinerary from this chat transcript. "
        "Respect every booking and timing the agent confirmed.\n\n" + transcript
    )
    print("\n📋 FINAL ITINERARY (structured)\n")
    print(plan.model_dump_json(indent=2))

    # --- Bonus: async-tool pattern --------------------------------------
    asyncio.run(async_tool_side_demo())


main()
