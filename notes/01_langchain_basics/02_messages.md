# Messages — The conversation building blocks

> 📖 **Source:** [Messages documentation](https://docs.langchain.com/oss/python/langchain/messages)
> ⏱️ **Reading time:** ~9 min
> 🎯 **Level:** Beginner

## What you'll learn

- The four message types and what each one represents
- When to use dict form vs class form (and why both exist)
- How tool calls flow through messages (the agent loop, demystified)
- How to attach images / audio / files (multimodal)
- The single biggest gotcha: `tool_call_id` mismatches

## Why this exists

A model is **stateless** — it doesn't remember anything between calls. The full conversation **is** the list of messages you pass in. Get this shape wrong and nothing else works: agents won't loop, tools won't trigger, traces look broken.

Every part of LangChain — agents, graphs, evaluators, streaming — revolves around a `messages` list. This is the **alphabet**. The rest of the stack is just words built from it.

## Mental model — the conversation tape

A conversation is a **tape**. Each model call rewinds the tape, reads everything, writes one new AIMessage at the end. Tools just glue extra messages onto the tape between model calls.

```
   tape position →   0          1         2          3              4

   [System]   ───►  [Human]   [AI]    [Tool]   [AI]
   "Travel    ───►  "Plan an  tool    "Araku   "Here's the
   planner"   ───►  Araku     calls   home-     plan: Day 1
                    trip"     search  stay,     coffee tour…"
                              hotels  ₹2,400/
                                      night"

           ◄─────── model reads the whole tape on every turn ───────►
```

You won't write this by hand most of the time — `create_agent` does it for you. Seeing it once makes the agent stop being magic.

## The four message types

| Type | Who creates it | What it carries |
|---|---|---|
| **SystemMessage** | You | Instructions / persona / rules. One per conversation, at the top. |
| **HumanMessage** | You (representing the user) | User input — text, images, audio, files. |
| **AIMessage** | The model | Model's response. May contain text, **tool_calls**, or both. |
| **ToolMessage** | You (after running a tool) | The result of a tool call. Must reference the AIMessage's `tool_call_id`. |

## Build it: minimal runnable example

A travel-planning chat for an Araku Valley trip. 📂 Runnable at [`examples/01_langchain_basics/02_messages/01_araku_chat.py`](../../examples/01_langchain_basics/02_messages/01_araku_chat.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

messages = [
    SystemMessage(
        "You are an Araku Valley travel planner. "
        "Reply in 2-3 short bullet points. Use INR for any prices."
    ),
    HumanMessage(
        "I have 2 days from Visakhapatnam in December. "
        "I like coffee plantations and tribal culture. What should I do?"
    ),
]

response = model.invoke(messages)  # response is an AIMessage
print(response.content)
```

## Going deeper

### Continuing a conversation — append and re-invoke

The model is stateless; the *list* carries state. 📂 Runnable at [`examples/01_langchain_basics/02_messages/02_multi_turn.py`](../../examples/01_langchain_basics/02_messages/02_multi_turn.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

messages = [
    SystemMessage("You are an Araku Valley travel planner. 2-3 bullets per reply."),
    HumanMessage("2 days from Visakhapatnam in December, coffee plantations and tribal culture."),
]
first = model.invoke(messages)
print("Turn 1:", first.content, "\n")

# Continue — append the previous AI reply, then the next user question
messages.append(first)
messages.append(HumanMessage("Add half a day to see the Borra Caves on the way back."))
second = model.invoke(messages)
print("Turn 2:", second.content)
```

Notice: nothing special about "memory" here. We just append to the list.

### Dict form vs class form — when to use each

Both work and can be mixed freely. 📂 Runnable at [`examples/01_langchain_basics/02_messages/03_two_forms.py`](../../examples/01_langchain_basics/02_messages/03_two_forms.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

# Class form (typed)
class_msgs = [
    SystemMessage("Reply in one line."),
    HumanMessage("Best filter coffee spot in Hyderabad?"),
]
print("Class form:", model.invoke(class_msgs).content)

# Dict form (OpenAI-compatible)
dict_msgs = [
    {"role": "system", "content": "Reply in one line."},
    {"role": "user",   "content": "Best filter coffee spot in Visakhapatnam?"},
]
print("Dict form: ", model.invoke(dict_msgs).content)
```

| Use class form when | Use dict form when |
|---|---|
| You want type safety / IDE autocomplete | You're round-tripping JSON from an API |
| You'll inspect `.tool_calls`, `.usage_metadata` later | The data is throwaway |
| You're attaching multimodal blocks | You want to look like the raw OpenAI API |

Dict-form role strings: `"system"`, `"user"`, `"assistant"`, `"tool"`.

### `content` vs `content_blocks`

`content` is the raw payload. `content_blocks` is a **normalized view** — Anthropic's "thinking" blocks and OpenAI's "reasoning" blocks both surface as the same `ReasoningContentBlock` type.

📂 Runnable at [`examples/01_langchain_basics/02_messages/04_content_blocks.py`](../../examples/01_langchain_basics/02_messages/04_content_blocks.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

prompt = (
    "A Hyderabad-to-Vizag Vande Bharat ticket costs ₹1,250 in CC. "
    "If a group of 7 books together with a 5% group discount, what's "
    "the total fare? Show your reasoning step by step."
)
response = model.invoke(prompt)

print("=== content (raw) ===")
print(response.content)

print("\n=== content_blocks (normalized) ===")
for block in response.content_blocks:
    print(f"[{block['type']}]", block.get("text", block))
```

When iterating model output, prefer `content_blocks` — it normalizes provider differences.

### Multimodal HumanMessage — analyze an image

Send a photo of a dish and ask what it is. The cleanest approach is to download the bytes yourself and pass a base64 data URL — that way any image host works, not just hosts OpenAI's fetcher trusts. 📂 Runnable at [`examples/01_langchain_basics/02_messages/05_multimodal.py`](../../examples/01_langchain_basics/02_messages/05_multimodal.py):

```python
import base64
import httpx
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

# OpenAI's vision endpoint cannot fetch from some image hosts (Wikimedia blocks it).
# Workaround: download the image ourselves and pass it as a base64 data URL.
img_url = "https://images.pexels.com/photos/7625056/pexels-photo-7625056.jpeg"
img_bytes = httpx.get(img_url, follow_redirects=True, timeout=20.0).content
img_b64 = base64.b64encode(img_bytes).decode()
data_url = f"data:image/jpeg;base64,{img_b64}"

msg = HumanMessage(content=[
    {"type": "text",      "text": "Which Indian dish is this? Reply in one line."},
    {"type": "image_url", "image_url": {"url": data_url}},
])

response = model.invoke([msg])
print(response.content)
```

**Why the data URL?** The docs show the simpler `{"type": "image", "url": "..."}` form. That works when the host is OpenAI-friendly (Pexels, Imgur, your own CDN). Hosts that require User-Agents or block hotlinking (Wikimedia, many CMS-hosted images) need the base64 workaround above.

Audio (`{"type": "audio", "base64": "...", "mime_type": "audio/wav"}`) and files (`{"type": "file", "url": "..."}`) follow the same pattern. From the doc: *"Not all models support all file types. Check the model provider's reference."*

### The full tool-call dance (without an agent wrapper)

This is what `create_agent` does for you under the hood. 📂 Runnable at [`examples/01_langchain_basics/02_messages/06_tool_dance.py`](../../examples/01_langchain_basics/02_messages/06_tool_dance.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool

load_dotenv()


@tool
def search_trains(source_station: str, dest_station: str) -> str:
    """Search Indian Railways trains between two stations on tomorrow's date.

    Args:
        source_station: Station code, e.g. 'BZA' for Vijayawada.
        dest_station: Station code, e.g. 'TPTY' for Tirupati.
    """
    # Stub — real impl would call IRCTC / NTES.
    return (
        f"Trains {source_station} → {dest_station} tomorrow:\n"
        "- 12734 Narayanadri Express · 18:20 → 04:55 · ₹2,150 (3A)\n"
        "- 22701 Vande Bharat Express · 06:00 → 13:30 · ₹1,985 (CC)"
    )


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
model_with_tools = model.bind_tools([search_trains])

# Turn 1 — model decides to call the tool
messages = [HumanMessage("Find me Vijayawada to Tirupati trains tomorrow")]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

print("=== AI's tool call ===")
for tc in ai_msg.tool_calls:
    print(tc["name"], tc["args"], tc["id"])

# Run each tool the model asked for, append a ToolMessage with matching id
for tc in ai_msg.tool_calls:
    result = search_trains.invoke(tc["args"])
    messages.append(ToolMessage(
        content=result,
        tool_call_id=tc["id"],   # MUST match exactly
        name=tc["name"],
    ))

# Turn 2 — model sees the tool result and writes the final answer
final = model_with_tools.invoke(messages)
print("\n=== Final reply ===")
print(final.content)
```

This loop is exactly what `create_agent` automates. Tool-call flow visualized:

```
   YOU CALL          MODEL DECIDES          YOU EXECUTE          MODEL ANSWERS
   ────────          ─────────────          ───────────          ─────────────
   HumanMessage  →   AIMessage              run tool fn      →   AIMessage
   ("trains      →   tool_calls=[           build ToolMessage→   (final reply
   BZA→TPTY")    →     search_trains(...)  ] (same id!)          with results)
                      content="" (empty)
```

## Common doubts (FAQ)

**Q: Why does my AIMessage have empty `.content`?**
A: It's a tool call. Check `.tool_calls`. Empty content + populated tool_calls is normal.

**Q: Can I have multiple SystemMessages?**
A: Technically yes; practically no. Providers handle it differently. Keep it to one, at the start.

**Q: My ToolMessage causes "tool_call_id mismatch" errors.**
A: The `tool_call_id` on ToolMessage must exactly match the `id` from the AIMessage's `tool_calls`. Copy it as a string, don't reconstruct it.

**Q: Dict form — does the "role" string have a standard set?**
A: Yes: `"system"`, `"user"`, `"assistant"`, `"tool"` — the OpenAI vocabulary. LangChain maps them to the four classes.

**Q: Can I edit conversation history mid-conversation?**
A: Yes — it's just a list. Drop messages, summarize, edit. This is how "context window trimming" and "summary memory" are implemented at the LangGraph layer.

**Q: When should I use `content` vs `content_blocks`?**
A: Use `content_blocks` when reading model output (it's normalized). Use `content` when constructing messages from raw provider data.

## Cheat sheet

| Task | Code |
|---|---|
| System + user | `[SystemMessage("..."), HumanMessage("...")]` |
| Continue convo | `messages.append(response); messages.append(HumanMessage("..."))` |
| Dict equivalent | `{"role": "user", "content": "..."}` |
| Read tool calls | `for tc in response.tool_calls: tc["name"], tc["args"], tc["id"]` |
| Build a ToolMessage | `ToolMessage(content=result, tool_call_id=tc["id"], name=tc["name"])` |
| Attach an image | `HumanMessage(content=[{"type":"text","text":"..."},{"type":"image","url":"..."}])` |
| Normalized output | `response.content_blocks` |

| Message order rule |
|---|
| System → Human → AI → (Tool → AI)* — provider APIs reject malformed sequences |

## Gotchas

1. **Order matters.** `[ToolMessage, AIMessage]` is invalid. Always System → Human → AI → Tool → AI → …
2. **Don't lose `tool_call_id`.** The whole agent loop depends on it matching exactly.
3. **`content_blocks` is lazy.** Parsed on access. If you mutate `content` directly, `content_blocks` won't update.
4. **Multimodal is provider-locked.** OpenAI `gpt-4o` handles images; smaller variants may not. Test, don't assume.

## Resources

- 📖 [Messages documentation](https://docs.langchain.com/oss/python/langchain/messages)
- 📖 [Message reference (API)](https://reference.langchain.com/python/langchain_core/messages/)
- 🔗 Related notes:
  - [Models](01_models.md) — what passes messages around
  - [Tools](03_tools.md) — how `tool_calls` are produced and consumed
  - [Streaming](05_streaming.md) — AIMessageChunk and concatenation
- 🐙 [OpenAI Chat API reference](https://platform.openai.com/docs/api-reference/chat) — useful for understanding the dict form
- 🐙 [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) — useful for `content_blocks` deep dive
