"""Tools — Build an AP travel-booking agent that uses every tool pattern.

This single exercise covers every subtopic from the Tools note:

  - @tool decorator + mandatory type hints
  - Defaults / optional args
  - Pydantic args_schema (richer schemas with validation)
  - Returning a dict (auto JSON-serialised into the ToolMessage)
  - ToolRuntime (state, context, store) — model never sees it
  - Async tool (`async def`)
  - Naming / description override
  - Error handling with wrap_tool_call middleware

THE TASK

Build a travel-booking agent for an Andhra Pradesh user with five tools,
each demonstrating a different pattern. Then ask:

    "Plan a 2-day trip from Hyderabad to Tirupati starting 2026-02-14
     using my preferred payment method. Include darshan timings and
     today's stock price for IRCTC."

The agent should call multiple tools; the script should print the final
plan. A retry middleware should gracefully handle the flaky stock tool.
"""

# ===== SOLUTION =====
import asyncio
import random
from dataclasses import dataclass
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool, ToolRuntime

load_dotenv()
random.seed(42)


# --- 1. Plain @tool with defaults / optional args -------------------------
# The most basic form. Type hints define the schema; defaults make args
# optional. The docstring is the model-facing description.
@tool
def search_homestays(city: str, max_price_inr: int = 3000) -> str:
    """Search homestays in an Andhra Pradesh city below a price cap.

    Args:
        city: City name, e.g. 'Tirupati', 'Visakhapatnam'.
        max_price_inr: Max price per night, default 3000.
    """
    listings = {
        "Tirupati":      ["Sri Krishna Nivas (₹1,800)", "Tirumala Stay (₹2,400)"],
        "Visakhapatnam": ["Beach Crest (₹2,200)", "Hill View Inn (₹2,950)"],
    }
    return "; ".join(listings.get(city, [f"No homestays under ₹{max_price_inr} in {city}"]))


# --- 2. @tool with a Pydantic args_schema ---------------------------------
# Pydantic gives per-field descriptions, validation (ge=, le=, Literal),
# and shows up nicely in the model's JSON Schema view.
class TrainBooking(BaseModel):
    source_code: str  = Field(description="Source station code (e.g. SC, BZA)")
    dest_code:   str  = Field(description="Destination station code (e.g. TPTY, VSKP)")
    travel_date: str  = Field(description="Travel date YYYY-MM-DD")
    travel_class: Literal["1A", "2A", "3A", "SL", "CC"] = Field(default="3A")


@tool(args_schema=TrainBooking)
def book_train(source_code: str, dest_code: str, travel_date: str,
               travel_class: str = "3A") -> dict:
    """Book an Indian Railways ticket between two stations."""
    # Tools can return DICTs — get auto-JSON-serialised into the ToolMessage.
    pnr = f"PNR{abs(hash((source_code, dest_code, travel_date))) % 10**10:010d}"
    return {
        "pnr": pnr,
        "route": f"{source_code} -> {dest_code}",
        "date": travel_date,
        "class": travel_class,
        "status": "CONFIRMED",
    }


# --- 3. @tool that reads runtime.context ----------------------------------
# Add a `runtime: ToolRuntime` parameter — the MODEL NEVER SEES IT.
# Use it for per-user secrets, preferences, identity.
@dataclass
class UserContext:
    user_id: str
    preferred_payment: Literal["UPI", "CreditCard", "NetBanking"]


@tool
def get_payment_method(runtime: ToolRuntime) -> str:
    """Get the current user's preferred payment method."""
    return runtime.context.preferred_payment


# --- 4. Async tool --------------------------------------------------------
# Same pattern as sync, just `async def`. Mix freely with sync tools.
@tool
async def get_darshan_timings(date: str) -> str:
    """Get Tirumala temple darshan timings on a given date.

    Args:
        date: Date YYYY-MM-DD.
    """
    await asyncio.sleep(0.05)  # pretend it's a slow API
    return (f"On {date}: Suprabhatam 3:00 AM, Sarva Darshan 8:00 AM - 11:00 PM, "
            "₹300 ticket ~1 hour wait.")


# --- 5. Tool with naming override + flaky behaviour for the middleware ----
# @tool("custom_name", description="...") overrides the default. Useful when
# the function name is awkward or the docstring isn't model-friendly.
@tool("get_irctc_stock_price",
      description="Get IRCTC's current NSE stock price by symbol.")
def _irctc_price(symbol: str) -> str:
    """Internal docstring — model doesn't see this."""
    # Fails ~50% of the time so the retry middleware has work to do.
    if random.random() < 0.5:
        raise ConnectionError("NSE feed timeout")
    return f"{symbol}: ₹780.45 (NSE, 16:00 IST)"


# --- 6. Error-handling middleware via @wrap_tool_call ---------------------
# Wrap tool calls. Retry transient errors; return a friendly ToolMessage
# on permanent failure so the model can recover gracefully.
#
# Because we're invoking the agent with ainvoke() (we have an async tool),
# the middleware must also be async — the decorator picks the right
# hook (sync wrap_tool_call vs async awrap_tool_call) from the function
# signature.
@wrap_tool_call
async def retry_transient_errors(request, handler):
    """Retry up to 3 times on ConnectionError; otherwise pass through."""
    last_err = None
    for attempt in range(1, 4):
        try:
            return await handler(request)
        except ConnectionError as e:
            last_err = e
            print(f"  [retry {attempt}/3] {e}")
    return ToolMessage(
        content=f"Stock feed unavailable after 3 retries: {last_err}",
        tool_call_id=request.tool_call["id"],
    )


# --- Wire everything into one agent ---------------------------------------
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(
    model=model,
    tools=[
        search_homestays,
        book_train,
        get_payment_method,
        get_darshan_timings,
        _irctc_price,          # the wrapped flaky tool
    ],
    middleware=[retry_transient_errors],
)

# The user's typed context drives get_payment_method.
me = UserContext(user_id="u_8821", preferred_payment="UPI")

# We use ainvoke because get_darshan_timings is an async tool.
# Sync agent.invoke() cannot drive async tools — it'd raise
# "StructuredTool does not support sync invocation".
async def main() -> None:
    result = await agent.ainvoke(
        {"messages": [{
            "role": "user",
            "content": (
                "Plan a 2-day trip from Hyderabad (SC) to Tirupati (TPTY) "
                "starting 2026-02-14 using my preferred payment method. "
                "Include darshan timings and today's IRCTC stock price."
            ),
        }]},
        context=me,
    )
    print("\n=== Final plan ===")
    print(result["messages"][-1].content)


asyncio.run(main())

# Why this exercise covers the topic:
#   * Five tools demonstrate the five tool patterns:
#       1. plain @tool with defaults                  -> search_homestays
#       2. Pydantic args_schema + dict return         -> book_train
#       3. ToolRuntime.context (hidden from model)    -> get_payment_method
#       4. async def tool                             -> get_darshan_timings
#       5. naming/description override                -> get_irctc_stock_price
#   * One wrap_tool_call middleware retries transient errors and turns
#     final failures into ToolMessages the model can read and respond to.
#   * Each tool has type hints (mandatory). Docstrings are written for
#     the model — they answer "when would I call this?".
