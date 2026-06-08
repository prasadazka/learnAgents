# Streaming + Event Streaming — Real-time output from models and agents

> 📖 **Sources:**
> - [Streaming documentation](https://docs.langchain.com/oss/python/langchain/streaming)
> - [Event Streaming documentation](https://docs.langchain.com/oss/python/langchain/event-streaming)
>
> ⏱️ **Reading time:** ~11 min
> 🎯 **Level:** Intermediate

## What you'll learn

- Stream tokens from a model in real time (`.stream()` / `.astream()`)
- Stream an agent's *graph execution* (`stream_mode="updates" | "messages" | "custom"`)
- Use the projection-based event API (`.stream_events(version="v3")`) for multi-channel UIs
- Tell `version="v2"` and `version="v3"` apart — they're independent APIs, not a progression
- Diagnose why your streaming is silently buffering

## Why this exists

**For users:** chat UIs feel dead without token streaming. >500ms of silence and the app feels broken.

**For developers:** event streaming is how you build progress bars, "agent is thinking…" indicators, intermediate tool-result previews, and live dashboards without bolting on observability after the fact.

In production agent UIs, you'll almost always use one of these. **Tokens for the assistant text, events for everything around it.**

## Mental model — two streams, two altitudes

```
   ┌─────────────────────────────────────────────────────────────┐
   │                                                             │
   │  TRAIN-WINDOW VIEW                                          │
   │  ┌────────────────────────────────────┐                     │
   │  │ "Day 1: Tirumala darshan slot…"    │ ← .stream()         │
   │  │ "Lunch at Mayuri restaurant…"      │   tokens / step     │
   │  └────────────────────────────────────┘                     │
   │                                                             │
   │  ENGINE-ROOM VIEW                                           │
   │  ┌────────────────────────────────────┐                     │
   │  │ [model] start                       │                    │
   │  │ [tool ] search_homestays(Tirupati)  │ ← .stream_events() │
   │  │ [tool ] result: 14 matches          │   typed events,    │
   │  │ [model] tokens: "Day 1: Tirumala…"  │   projections      │
   │  │ [state] turn=2  messages=[…]        │                    │
   │  └────────────────────────────────────┘                     │
   └─────────────────────────────────────────────────────────────┘
```

Most user-facing UIs need both views: train-window for the chat bubble, engine-room for the status indicators. v3's projections let you consume both from a single stream without running the agent twice.

## Two distinct APIs (NOT a progression)

| API | Yields | Version arg |
|---|---|---|
| **`.stream()` / `.astream()`** | Chunks of message content (tokens or step updates) | Pass `version="v2"` for the unified `StreamPart` format |
| **`.stream_events()` / `.astream_events()`** | Typed projections of every internal event | Pass `version="v3"` for the projection-based API |

Both are current. They belong to different methods with independent versioning — don't confuse the numbers.

## Build it: minimal runnable example (token streaming)

Stream a filter coffee recipe. 📂 Runnable at [`examples/01_langchain_basics/05_streaming/01_filter_coffee.py`](../../examples/01_langchain_basics/05_streaming/01_filter_coffee.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

prompt = (
    "Write the step-by-step recipe for South Indian filter coffee for 2 cups, "
    "in 6 short numbered steps. Use chicory blend, dabara tumbler set, milk, "
    "and palm sugar."
)

for chunk in model.stream(prompt):
    print(chunk.content, end="", flush=True)
print()  # final newline
```

Text scrolls into the terminal in real time. That's the absolute minimum.

## Going deeper

### Reconstruct the full message from chunks

Each chunk is an **AIMessageChunk** — an AIMessage that supports `+`. To rebuild the whole reply (and read token usage):

📂 Runnable at [`examples/01_langchain_basics/05_streaming/02_concatenate.py`](../../examples/01_langchain_basics/05_streaming/02_concatenate.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

full = None
for chunk in model.stream("Write a 4-line English poem about Visakhapatnam beach in October."):
    print(chunk.content, end="", flush=True)
    full = chunk if full is None else full + chunk

print("\n\n--- Reassembled ---")
print(full.content)
print("\nUsage:", full.usage_metadata)  # only on final chunk
```

### Async streaming

Same shape, `a`-prefixed. 📂 Runnable at [`examples/01_langchain_basics/05_streaming/03_async.py`](../../examples/01_langchain_basics/05_streaming/03_async.py):

```python
import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)


async def main():
    async for chunk in model.astream("Tell a 3-line Ugadi story for kids."):
        print(chunk.content, end="", flush=True)
    print()


asyncio.run(main())
```

### Agent stream — `stream_mode` controls what you see

The Streaming doc lists **three modes**:

| `stream_mode` | What you get (verbatim from the doc) |
|---|---|
| `"updates"` *(default)* | "Streams state updates after each agent step" |
| `"messages"` | "Streams tuples of (token, metadata) from any graph nodes where an LLM is invoked" |
| `"custom"` | "Streams custom data from inside your graph nodes using the stream writer" |

📂 Runnable at [`examples/01_langchain_basics/05_streaming/04_agent_updates.py`](../../examples/01_langchain_basics/05_streaming/04_agent_updates.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def search_recipes(dish: str) -> str:
    """Search a recipe database for an Andhra/Telangana dish.

    Args:
        dish: Name of the dish, e.g. 'pesarattu', 'gongura pachadi'.
    """
    recipes = {
        "pesarattu":          "Whole green gram batter, ginger-green chilli paste, onions, ghee, dosa tava.",
        "gongura pachadi":    "Sorrel leaves, red chillies, tamarind, garlic, sesame oil tempering.",
        "hyderabadi biryani": "Basmati rice, mutton, kachhi style dum, mint, saffron, fried onions.",
    }
    return recipes.get(dish.lower(), f"No recipe for {dish}.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[search_recipes])

config = {"configurable": {"thread_id": "demo-1"}}

print("--- stream_mode='updates' ---")
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Recipe for pesarattu?"}]},
    config=config,
    stream_mode="updates",
    version="v2",
):
    if chunk["type"] == "updates":
        for step, data in chunk["data"].items():
            print(f"  [{step}]", str(data)[:100], "…")
```

`version="v2"` gives a unified format: every chunk is a `StreamPart` dict with `type`, `ns`, and `data` keys. You can also pass a list (`stream_mode=["updates", "messages"]`) to interleave modes.

### `stream_events(version="v3")` — full execution as typed projections

Use this when you need the entire **execution trace** as a stream. 📂 Runnable at [`examples/01_langchain_basics/05_streaming/05_events_v3.py`](../../examples/01_langchain_basics/05_streaming/05_events_v3.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_train_fare(source_code: str, dest_code: str, klass: str = "3A") -> str:
    """Get the current IRCTC fare between two stations.

    Args:
        source_code: Source station code (e.g. 'BZA' for Vijayawada).
        dest_code:   Destination station code (e.g. 'TPTY' for Tirupati).
        klass:       Coach class. Default '3A'.
    """
    table = {
        ("BZA",  "TPTY", "3A"):  "₹1,285",
        ("BZA",  "TPTY", "SL"):  "₹420",
        ("SC",   "VSKP", "3A"):  "₹1,790",
        ("VSKP", "ARK",  "CC"):  "₹385",  # Vistadome to Araku
    }
    return table.get((source_code, dest_code, klass), "fare unknown")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_train_fare])

stream = agent.stream_events(
    {"messages": [{"role": "user",
                   "content": "What's the 3A fare from BZA to TPTY?"}]},
    version="v3",
)

print("--- text tokens ---")
for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)
print()
```

**Projections documented in v3:**

- `stream.messages` — LLM messages
  - `message.text` — text deltas
  - `message.reasoning` — reasoning/thinking deltas
  - `message.tool_calls` — streaming tool-call arg fragments
  - `message.output` — final concatenated message
  - `message.usage_metadata` / `message.usage`
- `stream.tool_calls` — tool execution lifecycle (start/end)
- `stream.values` — agent state snapshots
- `stream.output` — final state
- `stream.subagents` — sub-agent events (`subagent.messages`, `subagent.name`, `subagent.cause`, `subagent.graph_name`)
- `stream.extensions` — custom events from registered transformers

### Multiple projections in one consumer

📂 Runnable at [`examples/01_langchain_basics/05_streaming/06_multi_projection.py`](../../examples/01_langchain_basics/05_streaming/06_multi_projection.py):

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_movie_rating(title: str) -> str:
    """Get IMDb rating for a Tollywood film."""
    ratings = {"RRR": "7.8", "Eega": "7.7", "Jersey": "8.4", "Arjun Reddy": "8.0"}
    return ratings.get(title, "unknown")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_movie_rating])

stream = agent.stream_events(
    {"messages": [{"role": "user",
                   "content": "Compare ratings of RRR, Eega, and Jersey."}]},
    version="v3",
)

# Interleave projections — yields (projection_name, item) tuples
for name, item in stream.interleave("messages", "tool_calls", "values"):
    if name == "messages":
        print(item.text, end="", flush=True)
    elif name == "tool_calls":
        print(f"\n[tool] {item}")
    elif name == "values":
        print(f"\n[state] turn complete, {len(item.get('messages', []))} msgs")
```

`interleave(...)` is the sync way to merge projections; for async + multiple projections, the doc points to `asyncio.gather`.

## Choosing between the two APIs

**Use `.stream()` when:**
- You want token output for a chat UI and nothing else
- You want simple "update after each node" without learning the event schema

**Use `.stream_events(version="v3")` when:**
- You need to display tool calls, intermediate values, AND tokens in the same UI
- You're driving a multi-channel frontend (chat + sidebar + status badges)
- You want consumer-side filtering (just text? just tool args?) without rerunning

## Common doubts (FAQ)

**Q: Why is `model.stream()` not actually streaming — it returns all at once?**
A: Three usual causes:
1. You wrapped it in `with_structured_output()` — schema enforcement requires the full output.
2. Provider doesn't stream the model you picked.
3. A non-streaming step downstream (a parser, your code calling `.content` on a full message). Streaming requires every stage to support it.

**Q: How do I get usage / token counts when streaming?**
A: Only the **final chunk** has `usage_metadata` populated. Sum on the concatenated `AIMessageChunk` or read from the last chunk yielded.

**Q: What's `version="v2"` vs `version="v3"`?**
A: They belong to two different methods, not a progression:
- `.stream(version="v2")` — unified output format for `.stream()` / `.astream()`. Yields `StreamPart` dicts.
- `.stream_events(version="v3")` — the projection-based event API. Yields the typed projections above.

**Q: Can I stream tool outputs too?**
A: Yes — `stream_events` v3 emits tool start/end events. For *streaming inside a tool* (a long-running tool emitting progress), use `get_stream_writer()` and `stream_mode="custom"`.

**Q: Does streaming affect LangSmith traces?**
A: No — tracing is independent. Streamed runs trace fine.

**Q: My tool-call args look like partial JSON when streamed.**
A: They are. Tool-call argument chunks accumulate as strings. Don't try to parse them mid-stream — wait until they're complete.

## Cheat sheet

| Task | Code |
|---|---|
| Stream tokens (model) | `for c in model.stream("..."): print(c.content, end="")` |
| Concatenate chunks | `full = chunks[0]; for c in chunks[1:]: full = full + c` |
| Async stream | `async for c in model.astream("..."): ...` |
| Stream agent updates | `for c in agent.stream(input, stream_mode="updates", version="v2"): ...` |
| Stream agent tokens | `for c in agent.stream(input, stream_mode="messages", version="v2"): ...` |
| v3 events | `stream = agent.stream_events(input, version="v3")` |
| v3 text only | `for m in stream.messages: for d in m.text: print(d, end="")` |
| v3 tool calls only | `for tc in stream.tool_calls: ...` |
| Interleave projections | `stream.interleave("messages", "tool_calls", "values")` |

## Gotchas

1. **`with_structured_output()` kills streaming.** Schema enforcement requires the full output.
2. **A non-streaming step breaks the whole chain.** The bottleneck wins.
3. **Sync vs async streaming have the same shape but different lifetimes.** Sync iterators close on `break`; async ones need explicit close in long-running servers.
4. **`stream_mode="messages"` ≠ `stream.messages` projection.** They sound the same but they're different APIs:
   - `stream_mode="messages"` is for `.stream()`, yielding `(token, metadata)` tuples.
   - `stream.messages` is a projection of `.stream_events(version="v3")`, yielding typed message objects.
5. **Tool argument chunks may be partial JSON.** Don't parse mid-stream.

## Resources

- 📖 [Streaming documentation](https://docs.langchain.com/oss/python/langchain/streaming)
- 📖 [Event Streaming documentation](https://docs.langchain.com/oss/python/langchain/event-streaming)
- 📖 [LangGraph streaming overview](https://docs.langchain.com/oss/python/langgraph/streaming) — what's actually happening under the hood
- 🔗 Related notes:
  - [Models](01_models.md) — model-level `.stream()`
  - [Messages](02_messages.md) — `AIMessageChunk` concatenation
  - [Tools](03_tools.md) — `get_stream_writer()` from inside a tool
- 🐙 [`stream_events` source](https://github.com/langchain-ai/langchain/) — projection definitions
- 🎓 [LangChain Academy — Streaming agents](https://academy.langchain.com/)
