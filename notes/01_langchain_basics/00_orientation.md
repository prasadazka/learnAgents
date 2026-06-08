# Migrating from LangChain 0.x to 1.x

> 📖 **Source:** [LangChain 1.x Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
> ⏱️ **Reading time:** ~5 min
> 🎯 **Level:** Beginner (assumes some 0.x experience)

## What you'll learn

- What got **deleted** between 0.x and 1.x and what replaced it
- The single canonical 1.x agent pattern (`create_agent`)
- The five primitives every 1.x app is built from
- How to read older tutorials without copying outdated patterns

## Why this exists

If you used LangChain in 2023–2024, most of what you remember has moved or been removed. `AgentExecutor`, `LLMChain`, `ConversationBufferMemory`, manual `StructuredTool` wiring — gone or reshaped. Reading new code feels familiar enough to be confusing.

This note bridges that gap in 60 seconds.

## Mental model — the layer stack

LangChain 1.x is built as a stack. You hand kwargs to the top; the layers underneath assemble themselves.

```
   ┌────────────────────────────────────────────────────────┐
   │  YOUR APP                                              │
   │                                                        │
   │   create_agent(model=..., tools=..., checkpointer=...) │
   └───────────────────────┬────────────────────────────────┘
                           │
        ┌──────────────────┴──────────────────┐
        │                                     │
  ┌─────▼──────┐                  ┌───────────▼───────────┐
  │ chat model │                  │  langgraph runtime    │
  │ (provider) │                  │  (state · edges ·     │
  │            │                  │   checkpointer)       │
  └────────────┘                  └───────────────────────┘
```

In 0.x you assembled `LLMChain → Memory → Tool → AgentExecutor` by hand. In 1.x you hand the parts to `create_agent` as kwargs.

## What got deleted

| 0.x concept | 1.x replacement |
|---|---|
| `AgentExecutor` | `langchain.agents.create_agent` (one function, no class) |
| `LLMChain` / `ConversationChain` | Direct `.invoke()` on a model; chain with `\|` (LCEL) |
| `ConversationBufferMemory`, `ConversationSummaryMemory`, etc. | **Checkpointer** (`InMemorySaver`, `SqliteSaver`, `PostgresSaver`) passed to the agent |
| Custom `StructuredTool(...)` wiring | `@tool` decorator (works the same as late 0.x) |
| `BaseMessage` subclasses required everywhere | Dicts work too: `{"role": "user", "content": "..."}` |

## Build it: the canonical 1.x agent

A complete runnable example. 📂 Runnable at [`examples/01_langchain_basics/00_orientation/01_canonical_agent.py`](../../examples/01_langchain_basics/00_orientation/01_canonical_agent.py). Run with: `python examples/01_langchain_basics/00_orientation/01_canonical_agent.py`:

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_pnr_status(pnr_number: str) -> str:
    """Get the booking status of an Indian Railways PNR.

    Args:
        pnr_number: 10-digit PNR number from the ticket.
    """
    # In real life this would call IRCTC. Stubbed for the demo.
    table = {
        "8527419630": "CNF · Coach S5 · Berth 32 · Vijayawada (BZA) → Tirupati (TPTY) · 22:05",
        "1234567890": "RAC 7 · Class SL · Visakhapatnam (VSKP) → Secunderabad (SC) · 19:50",
    }
    return table.get(pnr_number, f"No booking found for PNR {pnr_number}.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(model=model, tools=[get_pnr_status])

result = agent.invoke({
    "messages": [{"role": "user", "content": "Check PNR 8527419630 for me"}]
})
print(result["messages"][-1].content)
```

Three things to notice:

1. **`init_chat_model("openai:gpt-4o-mini")`** — provider-prefixed string. One factory, all providers.
2. **Tools are just functions** with type hints + docstring. The docstring is what the model reads when deciding whether to call the tool.
3. **Input is always `{"messages": [...]}`** — even for a one-shot query. State lives in the messages list.

## The migration flow

```
   YOUR 0.x CODE                          YOUR 1.x CODE
   ─────────────                          ─────────────
   ChatOpenAI(model=...)            →     init_chat_model("openai:...")
   AgentExecutor(...)               →     create_agent(...)
   ConversationBufferMemory         →     checkpointer=InMemorySaver()
                                          + config={"thread_id": "..."}
   StructuredTool.from_function     →     @tool decorator
   HumanMessage(...)                →     class form OR
                                          {"role": "user", "content": "..."}
```

## The five primitives 1.x is built from

Every later concept assumes these. Learn them in order:

1. **[Models](01_models.md)** — chat models, `init_chat_model`, the 4 invocation modes
2. **[Messages](02_messages.md)** — 4 types (System/Human/AI/Tool), the universal data shape
3. **[Tools](03_tools.md)** — the `@tool` decorator, runtime injection
4. **[Structured output](04_structured_output.md)** — forcing the model to return typed data
5. **[Streaming](05_streaming.md)** — `.stream()` and `.stream_events()` for real-time output

## Common doubts (FAQ)

**Q: Can I still use `AgentExecutor` from 0.x?**
A: It's in `langchain-classic` for backwards compatibility, but new code should use `create_agent`. Tutorials referencing `AgentExecutor` are pre-1.x.

**Q: What happened to memory classes like `ConversationBufferMemory`?**
A: Replaced by **checkpointers**. You pass `checkpointer=InMemorySaver()` (dev) or `PostgresSaver(...)` (prod) into `create_agent`, plus a `thread_id` in the config. The agent persists messages itself.

**Q: Do I need class messages (`HumanMessage(...)`) or can I use dicts?**
A: Both work. Dict form (`{"role": "user", "content": "..."}`) is OpenAI-compatible and great for round-tripping JSON. Class form gives you typed access to `tool_calls`, `usage_metadata`, etc. Pick one style per file.

**Q: Does LCEL (`prompt | model | parser`) still work?**
A: Yes. The `|` chaining is unchanged. But for anything beyond simple pipelines, `create_agent` or LangGraph is more readable.

**Q: How do I migrate a 0.x project incrementally?**
A: Replace chains with direct `.invoke()` calls, swap `AgentExecutor` for `create_agent`, replace memory classes with a checkpointer + thread_id, and update tools to use the `@tool` decorator. Most 0.x code translates 1:1.

## Cheat sheet

| You want… | 0.x | 1.x |
|---|---|---|
| Construct a model | `ChatOpenAI(model="...")` | `init_chat_model("openai:...")` |
| Run an agent | `AgentExecutor(...)` | `create_agent(...)` |
| Pass messages | `[HumanMessage(...)]` | `[{"role": "user", "content": "..."}]` or class form |
| Add memory | `ConversationBufferMemory(...)` | `checkpointer=InMemorySaver()` + `thread_id` config |
| Define a tool | `StructuredTool.from_function(...)` | `@tool` decorator |
| Stream tokens | `model.stream(...)` | Same — unchanged |

## Resources

- 📖 [LangChain 1.x Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
- 📖 [LangChain Install](https://docs.langchain.com/oss/python/langchain/install)
- 🎓 [LangChain Academy](https://academy.langchain.com/) — free courses, all 1.x
- 🐙 [langchain-ai/langchain on GitHub](https://github.com/langchain-ai/langchain) — source, examples, releases
- 🔗 Next: [Models](01_models.md)
