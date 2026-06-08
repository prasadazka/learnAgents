"""Streaming — Build a live Tollywood-trivia agent across every streaming API.

This single exercise covers every subtopic from the Streaming note:

  - model.stream()                  — token streaming on a bare model
  - AIMessageChunk concatenation    — reassemble the full message
  - model.astream()                 — async token streaming
  - agent.stream(stream_mode="updates", version="v2")
                                    — graph-level updates per step
  - agent.stream(stream_mode="messages", version="v2")
                                    — LLM-token streaming inside an agent
  - agent.stream_events(version="v3")
                                    — projection-based event API
  - stream.interleave("messages", "tool_calls", "values")
                                    — merge multiple projections in order

THE TASK

A 5-part demo around Tollywood trivia. Each part exercises a different
streaming API. One movie-rating tool is shared across the agent parts.
"""

# ===== SOLUTION =====
import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)


# --- Part 1: bare model.stream() -- token streaming -----------------------
# Each yielded chunk is an AIMessageChunk. Print as they arrive for the
# classic "tokens-into-chat-bubble" UX.
print("[Part 1: model.stream] streaming a 2-line pitch for RRR...\n  ", end="")
for chunk in model.stream("Write a 2-line pitch for the film RRR."):
    print(chunk.content, end="", flush=True)
print("\n")


# --- Part 2: AIMessageChunk concatenation ---------------------------------
# AIMessageChunk supports `+`. Sum them to rebuild the whole message and
# read usage_metadata (only the FINAL chunk has it populated).
print("[Part 2: concatenate chunks]")
full = None
for chunk in model.stream("Two-word genre of Eega:"):
    print(chunk.content, end="", flush=True)
    full = chunk if full is None else full + chunk
print(f"\n  reassembled: {full.content!r}")
print(f"  usage:       {full.usage_metadata}\n")


# --- Part 3: async streaming with astream ---------------------------------
# Same shape, `a`-prefixed name. Use these inside FastAPI handlers or any
# code already inside an event loop.
print("[Part 3: astream] async streaming a 2-line pitch for Baahubali...\n  ", end="")


async def async_stream_demo() -> None:
    async for chunk in model.astream("Write a 2-line pitch for Baahubali."):
        print(chunk.content, end="", flush=True)
    print("\n")


asyncio.run(async_stream_demo())


# --- Setup: a small agent with a tool, used by Parts 4 + 5 ----------------
# When you .stream() an agent, you're streaming the GRAPH's execution, not
# raw tokens — so you get state updates AND token events together.
@tool
def get_movie_rating(title: str) -> str:
    """Get the IMDb rating for a Tollywood film."""
    ratings = {"RRR": "7.8", "Eega": "7.7", "Jersey": "8.4",
               "Baahubali": "8.0", "Pushpa": "7.6"}
    return ratings.get(title, "unknown")


agent = create_agent(model=model, tools=[get_movie_rating])
config = {"configurable": {"thread_id": "phase1-stream-demo"}}


# --- Part 4a: agent.stream(stream_mode="updates") -------------------------
# Yields a dict per agent step. Useful for showing "the model is calling
# the tool now" indicators in your UI.
print('[Part 4a: stream_mode="updates"]')
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Rating of Jersey?"}]},
    config=config,
    stream_mode="updates",
    version="v2",
):
    if chunk["type"] == "updates":
        for step, _data in chunk["data"].items():
            print(f"  step -> {step}")
print()


# --- Part 4b: agent.stream(stream_mode="messages") -- LLM tokens only -----
# Filters out everything except the (token_message, metadata) tuples from
# whatever LLM nodes the graph runs.
print('[Part 4b: stream_mode="messages"]\n  ', end="")
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Two-sentence appreciation of RRR."}]},
    config={"configurable": {"thread_id": "phase1-stream-demo-tokens"}},
    stream_mode="messages",
    version="v2",
):
    if chunk["type"] == "messages":
        token_msg, _metadata = chunk["data"]
        if token_msg.content:
            print(token_msg.content, end="", flush=True)
print("\n")


# --- Part 5: stream_events(version="v3") + multi-projection interleave ----
# v3 is the projection-based API: typed sub-streams you can consume
# independently. interleave() merges named projections by arrival time.
print('[Part 5: stream_events v3 + interleave]')
stream = agent.stream_events(
    {"messages": [{"role": "user",
                   "content": "Compare ratings of RRR and Jersey."}]},
    version="v3",
)

for name, item in stream.interleave("messages", "tool_calls", "values"):
    if name == "messages":
        # `item.text` is an iterable of token deltas for one LLM message.
        for delta in item.text:
            print(f"📝 {delta}", end="", flush=True)
    elif name == "tool_calls":
        # ToolCallStream — has tool_name + status.
        print(f"\n🔧 tool: {item.tool_name}")
    elif name == "values":
        # State snapshot dict; show how many messages live in state now.
        print(f"\n📊 state: {len(item.get('messages', []))} msgs")
print()

# Why this exercise covers the topic:
#   * Parts 1, 2, 3 cover the bare-model streaming surface: stream(),
#     chunk concatenation, and astream().
#   * Parts 4a and 4b cover agent.stream() at two altitudes — updates
#     (what just happened in the graph) and messages (only LLM tokens
#     from inside the graph).
#   * Part 5 uses the v3 event API: projections (messages, tool_calls,
#     values) consumed via interleave(...), the canonical multi-channel
#     UI pattern.
#   * version="v2" vs version="v3" appear side-by-side so the reader
#     sees they're independent APIs, not a progression.
