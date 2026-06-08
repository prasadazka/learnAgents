# Models — Chat models in LangChain 1.x

> 📖 **Source:** [Models documentation](https://docs.langchain.com/oss/python/langchain/models)
> ⏱️ **Reading time:** ~8 min
> 🎯 **Level:** Beginner

## What you'll learn

- Construct chat models from any provider (OpenAI, Anthropic, Google) with one factory
- Set the right parameters (`temperature`, `max_tokens`, `max_retries`)
- Use all four invocation modes: `invoke`, `stream`, `batch`, `ainvoke`
- Diagnose why a model call is slow, unreliable, or silent

## Why this exists

You can't do anything in LangChain without a model. Every agent, every chain, every evaluator starts with `model = init_chat_model(...)`. Get this layer right and the rest of the stack becomes "what do I plug into the model?"

The wrong mental model is thinking the model *is* your app. It isn't. A chat model is a **stateless function** — give it messages, get a message back. State, memory, tools, loops — those live in layers above.

## Mental model — the call pipeline

```
        ┌──────────────────────────────────────────────────┐
        │  YOUR CODE                                       │
        │  model.invoke([msg1, msg2, msg3])                │
        └──────────────────────┬───────────────────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │   retry loop (429/5xx)   │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │   HTTPS → provider API   │
                  └────────────┬─────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │  LangSmith trace emit    │
                  └────────────┬─────────────┘
                               │
                       ┌───────▼────────┐
                       │   AIMessage    │
                       └────────────────┘
```

Same input → same kind of output (modulo `temperature`). No hidden state.

## Build it: minimal runnable example

A Tollywood movie review classifier. 📂 Runnable at [`examples/01_langchain_basics/01_models/01_review_classifier.py`](../../examples/01_langchain_basics/01_models/01_review_classifier.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model("openai:gpt-4o-mini", temperature=0)

review = (
    "Pushpa Part 2 was a wild ride. Allu Arjun's screen presence is unreal "
    "and the action set pieces hit hard. Story dragged a bit in the middle "
    "but the climax made up for it. Definitely worth a theatre watch."
)
prompt = (
    "Classify this Tollywood movie review as POSITIVE, NEGATIVE, or MIXED. "
    f"Reply with only one word.\n\nReview: {review}"
)

response = model.invoke(prompt)
print(response.content)            # POSITIVE
print(response.usage_metadata)     # {'input_tokens': ..., 'output_tokens': ...}
```

Run:
```bash
python models_review_classifier.py
```

That's the absolute minimum: load env, build model, invoke, read result.

## Going deeper

### Two ways to construct a model

**1. `init_chat_model` (recommended for most apps)**

Same classifier idea, but swappable between providers. 📂 Runnable at [`examples/01_langchain_basics/01_models/02_provider_switch.py`](../../examples/01_langchain_basics/01_models/02_provider_switch.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

# Pick whichever provider has a key set in .env
PROVIDER_STR = "openai:gpt-4o-mini"
# PROVIDER_STR = "anthropic:claude-haiku-4-5-20251001"
# PROVIDER_STR = "google_genai:gemini-2.5-flash-lite"

model = init_chat_model(PROVIDER_STR, temperature=0)
response = model.invoke("Which river flows through Vijayawada?")
print(f"[{PROVIDER_STR}] {response.content}")
```

Switch providers by changing one string. The rest of your code never changes.

**2. Direct class import (when you need provider-specific kwargs)**

Some providers expose kwargs the factory doesn't surface. Drop to the direct class. 📂 Runnable at [`examples/01_langchain_basics/01_models/03_direct_class.py`](../../examples/01_langchain_basics/01_models/03_direct_class.py):

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# frequency_penalty is OpenAI-specific — not on the factory
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    frequency_penalty=0.5,
    presence_penalty=0.3,
)

response = model.invoke("Write one threatening line a Tollywood villain might say to the hero.")
print(response.content)
```

**Rule of thumb:** start with `init_chat_model`. Drop to direct classes only when you need a kwarg the factory doesn't expose.

### Common parameters (cross-provider)

| Param | What it does | Sensible default |
|---|---|---|
| `temperature` | 0 = deterministic, 1 = creative | **0 for any tool-calling agent**, 0.7+ for creative writing |
| `max_tokens` | Output token cap | Set it — protects against runaway costs |
| `timeout` | Per-request seconds | Default; raise if you call slow models |
| `max_retries` | Auto-retry on 429/5xx | 6 (default). Does **not** retry 401/404. |

Verified quote from the docs: *"Network errors, rate limits (429), and server errors (5xx) are retried automatically. Client errors such as 401 (unauthorized) or 404 are not retried."*

### The four invocation modes

Each mode has its own complete runnable example below.

**1. `invoke` — one shot, blocking.** 📂 Runnable at [`examples/01_langchain_basics/01_models/04_invoke.py`](../../examples/01_langchain_basics/01_models/04_invoke.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

prompt = (
    "I'm visiting Tirupati for the first time. Suggest one must-do at the "
    "Tirumala temple and one nearby spot to visit on the way down. "
    "One line each."
)
response = model.invoke(prompt)
print(response.content)
```

**2. `stream` — tokens as they arrive.** 📂 Runnable at [`examples/01_langchain_basics/01_models/05_stream.py`](../../examples/01_langchain_basics/01_models/05_stream.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.6)

prompt = (
    "Write a short 4-line English poem about Araku Valley at sunrise — "
    "coffee plantations, mist, the toy train."
)

print("Streaming...\n")
for chunk in model.stream(prompt):
    print(chunk.content, end="", flush=True)
print()
```

Each `chunk` is an `AIMessageChunk` — an AIMessage that supports `+`. Full deep-dive in [Streaming](05_streaming.md).

**3. `batch` — N parallel requests.** 📂 Runnable at [`examples/01_langchain_basics/01_models/06_batch.py`](../../examples/01_langchain_basics/01_models/06_batch.py):

```python
import time
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

questions = [
    "District headquarters of Anantapur district?",
    "District headquarters of East Godavari district?",
    "District headquarters of Chittoor district?",
    "District headquarters of Krishna district?",
    "District headquarters of Visakhapatnam district?",
]

t0 = time.perf_counter()
answers = model.batch(questions)
elapsed = time.perf_counter() - t0

for q, a in zip(questions, answers):
    print(f"{q:50s} → {a.content.strip()}")
print(f"\n({len(questions)} calls in {elapsed:.2f}s)")
```

`model.batch_as_completed(...)` returns results as they finish — useful for evals where ordering doesn't matter.

**4. `ainvoke` — async one shot.** 📂 Runnable at [`examples/01_langchain_basics/01_models/07_async.py`](../../examples/01_langchain_basics/01_models/07_async.py):

```python
import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)


async def main():
    response = await model.ainvoke(
        "Name three players from the Sunrisers Hyderabad current squad, comma-separated."
    )
    print(response.content)


asyncio.run(main())
```

`astream`, `abatch` follow the same `a`-prefix pattern. Use these in FastAPI, async pipelines, or anywhere you're already inside an event loop.

### Inputs `invoke` accepts

All three forms below produce the same result. 📂 Runnable at [`examples/01_langchain_basics/01_models/08_input_forms.py`](../../examples/01_langchain_basics/01_models/08_input_forms.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

# Plain string (shortest form)
r1 = model.invoke("Name one place I should visit in Visakhapatnam.")

# Dict form (OpenAI-compatible)
r2 = model.invoke([{"role": "user", "content": "Name one place I should visit in Visakhapatnam."}])

# Class form (typed)
r3 = model.invoke([HumanMessage(content="Name one place I should visit in Visakhapatnam.")])

for r in (r1, r2, r3):
    print(r.content)
```

For multi-turn (system prompt + question), pass a list. See [Messages](02_messages.md) for the full message API.

## Common doubts (FAQ)

**Q: Why is my streaming silent / all-at-once?**
A: Three usual causes:
1. You wrapped the model in `with_structured_output()` — schema enforcement requires the full output, so streaming buffers.
2. The model/provider doesn't support token streaming for that call type.
3. Some downstream step in your chain doesn't support streaming. Every stage must.

**Q: How do I switch from OpenAI to Anthropic without rewriting code?**
A: Change the string: `init_chat_model("anthropic:claude-haiku-4-5-20251001")`. The model object exposes the same `.invoke()`, `.stream()`, `.batch()` — nothing else changes.

**Q: What `temperature` should I use?**
A: **For tool-calling agents → always 0.** Higher temperatures make tool-argument generation flaky. For creative writing → 0.7–1.0. For everything else → 0 by default.

**Q: My calls fail with 401. Should I increase `max_retries`?**
A: No. 401 means a bad/missing API key. `max_retries` doesn't retry client errors. Fix the key.

**Q: I see `usage_metadata` on `invoke` results but not on stream chunks.**
A: Only the **final chunk** has it populated. Either sum on the concatenated `AIMessageChunk`, or read it from the last chunk yielded.

**Q: Do I need `LANGSMITH_API_KEY` to use the model?**
A: No — the model works without it. With it set, every call is traced to LangSmith. Free tier covers personal projects easily.

## Cheat sheet

| Task | Code |
|---|---|
| Construct (recommended) | `init_chat_model("openai:gpt-4o-mini", temperature=0)` |
| Single call | `model.invoke("text")` |
| Stream tokens | `for c in model.stream("text"): print(c.content, end="")` |
| Batch N requests | `model.batch(["q1", "q2"])` |
| Async | `await model.ainvoke("text")` |
| Switch provider | Change string: `"anthropic:claude-haiku-4-5-20251001"` |
| Get token usage | `response.usage_metadata` |

## Gotchas

1. **Streaming silently degrades** if any downstream step doesn't support it. Whole pipeline matters.
2. **`temperature=0` is your default for agents.** Higher = flaky tool calls.
3. **`max_retries` does not retry 401/404.** Fix the actual problem.
4. **Provider-prefixed strings need the provider package installed.** `openai:...` requires `langchain-openai`; `anthropic:...` requires `langchain-anthropic`.

## Resources

- 📖 [Models documentation](https://docs.langchain.com/oss/python/langchain/models) (source for every claim in this note)
- 📖 [Chat model reference](https://reference.langchain.com/python/langchain_core/language_models/) — every parameter, every method
- 🔗 Related notes:
  - [Messages](02_messages.md) — what you pass into `invoke`
  - [Tools](03_tools.md) — giving the model actions to take
  - [Streaming](05_streaming.md) — deep dive on `.stream()` and `.stream_events()`
- 🐙 [langchain-ai/langchain on GitHub](https://github.com/langchain-ai/langchain)
- 🎓 [LangChain Academy](https://academy.langchain.com/)
