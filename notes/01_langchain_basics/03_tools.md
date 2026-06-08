# Tools — Letting the model take actions

> 📖 **Source:** [Tools documentation](https://docs.langchain.com/oss/python/langchain/tools)
> ⏱️ **Reading time:** ~10 min
> 🎯 **Level:** Beginner → Intermediate

## What you'll learn

- Define a tool with the `@tool` decorator and have a model call it
- Use type hints + docstrings to drive the schema the model sees
- Use Pydantic for richer arg schemas with validation
- Access state and context inside a tool via `ToolRuntime`
- Handle tool errors so the agent recovers instead of crashing

## Why this exists

A bare model only produces text. Tools turn it into an **agent** — it can look up a PNR, fetch a cricket score, book a movie ticket, query a database. Every agent is "a model + a list of tools + a loop". Without tools, there's nothing for the model to act on; with tools, you've built an autonomous worker.

## Mental model — a tool is a labelled button

```
   ┌───────────────────────────────────────────────────────┐
   │  TOOL CARD (this is what the model sees)              │
   │                                                       │
   │   name:  get_movie_info                               │
   │   desc:  "Get release year, director and rating for a │
   │          Tollywood film by name."                     │
   │   args:  { film_name: str (required) }                │
   └─────────────────────┬─────────────────────────────────┘
                         │
                  model picks it,
                  fills the args
                         │
                         ▼
                ┌────────────────────┐
                │  YOUR PYTHON FN    │
                │  runs              │
                └────────┬───────────┘
                         │
                  returns string / dict / Command
                         │
                         ▼
                model writes final reply
```

The card is your function name + docstring + type hints. The wiring is your function body.

## Build it: minimal runnable example

A Tollywood movie info lookup. 📂 Runnable at [`examples/01_langchain_basics/03_tools/01_movie_info.py`](../../examples/01_langchain_basics/03_tools/01_movie_info.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_movie_info(film_name: str) -> str:
    """Get release year, director and IMDb rating for a Tollywood film by name.

    Args:
        film_name: Title of the film, e.g. "RRR" or "Eega".
    """
    catalog = {
        "rrr":               "2022 · S. S. Rajamouli · 7.8",
        "eega":              "2012 · S. S. Rajamouli · 7.7",
        "baahubali":         "2015 · S. S. Rajamouli · 8.0",
        "arjun reddy":       "2017 · Sandeep Reddy Vanga · 8.0",
        "jersey":            "2019 · Gowtam Tinnanuri · 8.4",
        "pushpa":            "2021 · Sukumar · 7.6",
        "ala vaikunthapurramuloo": "2020 · Trivikram Srinivas · 7.3",
    }
    return catalog.get(film_name.lower(), f"No record found for {film_name!r}.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_movie_info])

result = agent.invoke({
    "messages": [{"role": "user", "content": "Tell me about Eega and Jersey."}]
})
print(result["messages"][-1].content)
```

The model sees:
- **Name:** `get_movie_info`
- **Description:** the first line of the docstring
- **Args schema:** `{film_name: string, required}` from the type hint + Args section

## Going deeper

### Type hints are mandatory

Without type hints, the tool has no schema and the model can't call it correctly.

```python
# BAD — fails silently with a malformed schema
@tool
def get_movie_info(film_name):
    ...

# GOOD
@tool
def get_movie_info(film_name: str) -> str:
    ...
```

### Defaults and optional args

📂 Runnable at [`examples/01_langchain_basics/03_tools/02_search_restaurants.py`](../../examples/01_langchain_basics/03_tools/02_search_restaurants.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def search_restaurants(city: str, cuisine: str = "any", min_rating: float = 4.0) -> str:
    """Search restaurants in an Andhra/Telangana city by cuisine and minimum rating.

    Args:
        city: City name, e.g. "Hyderabad", "Visakhapatnam".
        cuisine: Cuisine filter, e.g. "andhra meals", "biryani". Default "any".
        min_rating: Minimum star rating out of 5. Default 4.0.
    """
    results = {
        ("hyderabad",     "biryani"):      "Paradise (4.3), Bawarchi (4.4), Shah Ghouse (4.5)",
        ("visakhapatnam", "seafood"):      "Dharani (4.4), Sea Inn (4.2), Sai Priya (4.3)",
        ("vijayawada",    "andhra meals"): "Babai Hotel (4.4), Minerva Coffee Shop (4.2), RR Durbar (4.5)",
        ("guntur",        "biryani"):      "Bawarchi Guntur (4.3), Pakwaan (4.2)",
    }
    key = (city.lower(), cuisine.lower())
    return results.get(key, f"No results for {cuisine} in {city} at {min_rating}+ rating.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[search_restaurants])

result = agent.invoke({
    "messages": [{"role": "user", "content": "Find me top biryani spots in Hyderabad"}]
})
print(result["messages"][-1].content)
```

### Pydantic for richer arg schemas

Use Pydantic when you want per-field descriptions or validation. 📂 Runnable at [`examples/01_langchain_basics/03_tools/03_pydantic_booking.py`](../../examples/01_langchain_basics/03_tools/03_pydantic_booking.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


class TrainBooking(BaseModel):
    source_code: str = Field(description="Source station code, e.g. 'BZA' (Vijayawada), 'SC' (Secunderabad)")
    dest_code:   str = Field(description="Destination station code, e.g. 'TPTY' (Tirupati), 'VSKP' (Visakhapatnam)")
    travel_date: str = Field(description="Date of travel in YYYY-MM-DD format")
    travel_class: str = Field(
        default="3A",
        description="Coach class: 1A, 2A, 3A, SL, CC, 2S",
    )


@tool(args_schema=TrainBooking)
def book_train_ticket(source_code: str, dest_code: str, travel_date: str, travel_class: str = "3A") -> str:
    """Book an Indian Railways ticket between two stations."""
    pnr = f"PNR{abs(hash((source_code, dest_code, travel_date))) % 10**10:010d}"
    return (
        f"Booking confirmed!\n"
        f"  PNR:    {pnr}\n"
        f"  Route:  {source_code} → {dest_code}\n"
        f"  Date:   {travel_date}\n"
        f"  Class:  {travel_class}"
    )


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[book_train_ticket])

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Book me Vijayawada (BZA) to Tirupati (TPTY) on 15 December 2026 in 2A"
    }]
})
print(result["messages"][-1].content)
```

### Return values — string, dict, or Command

Tools can return:
- **A string** — most common; becomes the ToolMessage's content as-is.
- **A dict / Pydantic model** — auto-serialized to JSON string.
- **A `Command`** — mutate agent state directly. Covered in LangGraph notes.

📂 Runnable at [`examples/01_langchain_basics/03_tools/04_structured_return.py`](../../examples/01_langchain_basics/03_tools/04_structured_return.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_aqi(city: str) -> dict:
    """Get current Air Quality Index reading for an Andhra/Telangana city.

    Args:
        city: City name, e.g. "Hyderabad", "Visakhapatnam".
    """
    readings = {
        "hyderabad":     {"aqi": 156, "pm25": 78, "category": "Unhealthy"},
        "visakhapatnam": {"aqi": 88,  "pm25": 34, "category": "Moderate"},
        "vijayawada":    {"aqi": 112, "pm25": 46, "category": "Moderate"},
        "tirupati":      {"aqi": 72,  "pm25": 28, "category": "Satisfactory"},
    }
    return readings.get(city.lower(), {"error": f"No data for {city}"})


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_aqi])

result = agent.invoke({
    "messages": [{"role": "user", "content": "How is the air in Hyderabad today? Should I go for a run?"}]
})
print(result["messages"][-1].content)
```

The dict gets JSON-serialized before becoming a ToolMessage content. The model reads the JSON and answers in natural language.

### `ToolRuntime` — access state and context

Some tools need conversation state, the user's context, or the persistent store. Add a `runtime: ToolRuntime` parameter — **the model never sees it** (per the docs). 📂 Runnable at [`examples/01_langchain_basics/03_tools/05_runtime_context.py`](../../examples/01_langchain_basics/03_tools/05_runtime_context.py):

```python
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime

load_dotenv()


@dataclass
class UserContext:
    user_id: str
    preferred_payment: str


@tool
def get_recent_orders(runtime: ToolRuntime) -> str:
    """Get the current user's last 3 Flipkart orders."""
    user_id = runtime.context.user_id

    # In real life: db.query("SELECT … WHERE user_id = ?", user_id)
    fake_db = {
        "u_8821": [
            "Boat Rockerz 450 (Black)  · ₹1,499 · Delivered",
            "Prestige Iron · ₹1,249 · Out for delivery",
            "Mi Power Bank 20000mAh · ₹1,799 · Cancelled",
        ],
    }
    orders = fake_db.get(user_id, [])
    return "\n".join(orders) or f"No orders for user {user_id}."


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_recent_orders])

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Show me my recent orders"}]},
    context=UserContext(user_id="u_8821", preferred_payment="UPI"),
)
print(result["messages"][-1].content)
```

Three runtime accessors:
- `runtime.state` — full agent state (`{"messages": [...], ...}`)
- `runtime.context` — typed config passed at `agent.invoke(..., context=...)`
- `runtime.store` — cross-thread Store (long-term memory; see LangGraph persistence notes)

### Async tools — for I/O-bound calls

Use `async def` — everything else stays the same. 📂 Runnable at [`examples/01_langchain_basics/03_tools/06_async_cricket.py`](../../examples/01_langchain_basics/03_tools/06_async_cricket.py):

```python
import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
async def get_live_score(match_id: str) -> str:
    """Get live score for an ongoing IPL match.

    Args:
        match_id: Cricbuzz-style match id, e.g. 'SRH_vs_CSK_2026_42'.
    """
    # Real version: await httpx.AsyncClient().get("https://api.cricbuzz...")
    await asyncio.sleep(0.2)  # pretend it's a slow API
    return f"[{match_id}] SRH 174/3 (18.0) chasing CSK 192/5 (20). 18 needed off 12."


async def main() -> None:
    model = init_chat_model("openai:gpt-4o-mini", temperature=0)
    agent = create_agent(model=model, tools=[get_live_score])

    result = await agent.ainvoke({
        "messages": [{"role": "user", "content": "Live score for SRH_vs_CSK_2026_42?"}]
    })
    print(result["messages"][-1].content)


asyncio.run(main())
```

Mix sync and async tools freely — the agent handles dispatch.

### Naming and description overrides

When the function name is awkward or the docstring isn't a good model-facing description:

```python
@tool("currency_convert", description="Convert an INR amount to USD using today's spot rate.")
def _convert_impl(inr_amount: float) -> str:
    """Internal docstring — model won't see this."""
    rate = 84.20
    return f"₹{inr_amount:,.2f} = ${inr_amount / rate:,.2f} at ₹{rate}/USD"
```

**Conventions (from the docs):**
- `snake_case` names — *"Prefer `snake_case` for tool names…to improve compatibility across providers."*
- Description should answer "**when** would the model call this?"

**Not in the docs but worth knowing**: large tool lists tend to hurt model recall on tool selection. There's no documented hard limit — measure for your model, and split into specialists via multi-agent routing if you see accuracy drop.

### Error handling with middleware

If a tool raises, the default is to crash the agent. Better — catch errors and turn them into ToolMessages the model can recover from. 📂 Runnable at [`examples/01_langchain_basics/03_tools/07_error_middleware.py`](../../examples/01_langchain_basics/03_tools/07_error_middleware.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool

load_dotenv()


@tool
def get_stock_price(symbol: str) -> str:
    """Get last traded price for an NSE-listed stock by symbol.

    Args:
        symbol: NSE symbol like 'RELIANCE', 'TCS', 'INFY'.
    """
    prices = {"RELIANCE": "₹2,847.30", "TCS": "₹4,082.55", "INFY": "₹1,761.20"}
    if symbol not in prices:
        raise KeyError(f"Symbol {symbol!r} not found in NSE feed")
    return prices[symbol]


@wrap_tool_call
def handle_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: {e}. Try a different symbol or ask the user to confirm.",
            tool_call_id=request.tool_call["id"],
        )


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(
    model=model,
    tools=[get_stock_price],
    middleware=[handle_errors],
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the price of HDFCBANK and INFY?"}]
})
print(result["messages"][-1].content)
```

The agent gracefully tells the user HDFCBANK wasn't found and still answers about INFY. Middleware deep-dive is its own topic.

### How a tool call actually flows

```
   1. user             "What's the AQI in Hyderabad?"
                                │
                                ▼
   2. AIMessage        tool_calls=[{name:"get_aqi", args:{"city":"Hyderabad"},
                                    id:"call_42"}]
                                │
                                ▼
   3. agent            runs get_aqi("Hyderabad") → {"aqi":156, …}
                                │
                                ▼
   4. ToolMessage      content="{aqi:156…}"  tool_call_id="call_42"
                                │
                                ▼
   5. AIMessage        "Hyderabad AQI is 156 (Unhealthy). Better skip the
                       outdoor run today."
```

Step 3 is the entire reason tools exist: that's where **your code** runs.

## Common doubts (FAQ)

**Q: The model isn't calling my tool. Why?**
A: Almost always one of:
- (a) docstring is missing or vague,
- (b) tool name is unclear,
- (c) too many other tools are competing.

The model picks tools based on description quality. Write the description for a junior dev reading it cold.

**Q: Can a tool return another tool call?**
A: Not directly. But it can return a `Command` that updates state, which can route to another node that calls a different tool. Handoffs / sub-agents work this way (covered in LangGraph notes).

**Q: Should I `@tool`-decorate every function in my app?**
A: No. Only decorate the ones you want the model to choose between. Helper functions stay as plain Python.

**Q: What's the difference between a tool and structured output?**
A: Tools are for **actions** (do something, fetch something). Structured output is for **shaping the final answer** into JSON. Don't use one for the other. (Deep dive in [Structured Output](04_structured_output.md).)

**Q: How do I pass secrets to a tool without the model seeing them?**
A: Either close over them at definition time, or pass via `runtime.context`. Never put them in args (the model sees args).

**Q: Can a tool call another tool?**
A: Tools are plain functions — you can call other functions from inside. But for *model-driven* multi-step work, return control to the agent and let it call the next tool.

## Cheat sheet

| Task | Code |
|---|---|
| Define a tool | `@tool def name(arg: str) -> str: """desc."""; ...` |
| With Pydantic schema | `@tool(args_schema=MyModel) def name(...): ...` |
| Override name/desc | `@tool("custom_name", description="...")` |
| Access state | `def tool_fn(arg: str, runtime: ToolRuntime) -> str:` |
| Access user context | `runtime.context.user_id` |
| Access long-term store | `runtime.store` |
| Async tool | `@tool async def fetch(url: str) -> str: ...` |
| Wire into agent | `create_agent(model, tools=[my_tool])` |
| Error middleware | `@wrap_tool_call def handle(req, handler): try: ...` |

## Gotchas

1. **Type hints are not optional.** A tool without them fails silently — the model gets a malformed schema.
2. **Docstring quality drives call rate.** "Get score" is bad. "Get the live score for an ongoing IPL match by match id" is good.
3. **`ToolRuntime` injection is by parameter type, not position.** Add it anywhere in the signature.
4. **Tools should be deterministic-ish.** If a tool can fail, return an error string the model can read, not raise (unless you have middleware).
5. **Large tool lists tend to hurt recall.** General LLM behavior. Measure; split with multi-agent routing if accuracy drops.

## Resources

- 📖 [Tools documentation](https://docs.langchain.com/oss/python/langchain/tools)
- 📖 [Tool reference (API)](https://reference.langchain.com/python/langchain_core/tools/)
- 🔗 Related notes:
  - [Messages](02_messages.md) — how `tool_calls` and `ToolMessage` link up
  - [Structured Output](04_structured_output.md) — the action-vs-shape distinction
  - [Models](01_models.md) — `.bind_tools()` for using tools without an agent
- 🐙 [@tool decorator source](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/tools/convert.py)
- 🎓 [LangChain Academy — Tool-using agents](https://academy.langchain.com/)
