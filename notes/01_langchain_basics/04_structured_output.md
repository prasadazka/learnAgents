# Structured Output — Make the model return JSON, reliably

> 📖 **Sources:**
> - Model-level `with_structured_output` — [Models documentation](https://docs.langchain.com/oss/python/langchain/models)
> - Agent-level `response_format` — [Structured Output documentation](https://docs.langchain.com/oss/python/langchain/structured-output)
>
> ⏱️ **Reading time:** ~10 min
> 🎯 **Level:** Beginner → Intermediate

> Provider-specific kwargs (`method=`, `strict=`, defaults) below are verified directly from the installed `ChatOpenAI` and `ChatAnthropic` signatures.

## What you'll learn

- Force the model to return data matching a schema (Pydantic / TypedDict / JSON Schema)
- Choose the right `method=` per provider (and when `strict=True` helps)
- Tell model-level and agent-level structured output apart
- Avoid the most common failure: streaming + structured output don't mix

## Why this exists

Free-text output is fine for chat replies. For everything else — Zomato review classification, address extraction from a chat, eval scoring, routing decisions — you need a **guaranteed shape**. Without structured output, you're writing regex against LLM prose; with it, you get `result.rating == 4` and an IDE that autocompletes it.

It's the foundation for LLM-as-a-judge evaluators, routing in multi-agent setups, and any final answer that needs to be machine-readable.

## Mental model — schema as a fill-in form

```
   YOU GIVE THE MODEL                       YOU GET BACK
   ─────────────────                        ────────────

   "Classify this review:"                  ┌─────────────────────┐
                                            │ ReviewClassification│
   ┌─────────────────────┐                  │                     │
   │ ReviewClassification│        ──►       │ sentiment="positive"│
   │ ─────────────────── │     (constraint  │ rating=5            │
   │ sentiment: str      │      applied     │ keywords=[          │
   │ rating: int (1-5)   │      DURING      │   "biryani",        │
   │ keywords: list[str] │      generation) │   "service"]        │
   └─────────────────────┘                  └─────────────────────┘
```

The structure isn't post-processing magic — it's a constraint applied *during* generation. That's why native JSON Schema modes are much more reliable than parsing JSON after the fact.

## Two flavors

LangChain 1.x has structured output at two layers. They look similar but solve different problems:

| Flavor | API | When |
|---|---|---|
| **Model-level** | `model.with_structured_output(Schema)` | One-shot extraction / classification with no tool-calling loop |
| **Agent-level** | `create_agent(model, tools, response_format=Schema)` | Agent runs, uses tools, then returns the final answer in your schema |

Most of this note is the model-level API. Agent-level is at the bottom.

## Build it: minimal runnable example (model-level)

Classify a Zomato restaurant review for a Hyderabad biryani place. 📂 Runnable at [`examples/01_langchain_basics/04_structured_output/01_zomato_review.py`](../../examples/01_langchain_basics/04_structured_output/01_zomato_review.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

load_dotenv()


class ZomatoReview(BaseModel):
    sentiment: Literal["positive", "negative", "mixed"] = Field(
        description="Overall sentiment of the review."
    )
    rating:    int = Field(ge=1, le=5, description="Star rating 1-5.")
    keywords:  list[str] = Field(description="Key dishes or aspects mentioned.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
structured = model.with_structured_output(ZomatoReview)

review = (
    "Went to Paradise in Banjara Hills last Sunday. The mutton biryani was "
    "absolutely on point — perfectly cooked rice and tender meat. "
    "Service was a bit slow but staff was polite. Would go again."
)

result = structured.invoke(f"Classify this restaurant review:\n\n{review}")
print(type(result).__name__)   # ZomatoReview
print("Sentiment:", result.sentiment)
print("Rating:   ", result.rating)
print("Keywords: ", result.keywords)
```

Two things happen:
1. The model is told (via JSON Schema) the exact output shape.
2. The response is validated and parsed into a `ZomatoReview` instance.

## Going deeper

### Schema option A — Pydantic BaseModel (recommended)

Best for almost everything: typed access, defaults, per-field descriptions, validation. 📂 Runnable at [`examples/01_langchain_basics/04_structured_output/02_wedding_planner.py`](../../examples/01_langchain_basics/04_structured_output/02_wedding_planner.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

load_dotenv()


class WeddingPlan(BaseModel):
    bride_name:    str = Field(description="Name of the bride.")
    groom_name:    str = Field(description="Name of the groom.")
    venue_city:    str = Field(description="City where the wedding will happen.")
    venue_type:    Literal["kalyana_mandapam", "destination", "farmhouse", "temple"] = Field(
        description="Type of venue."
    )
    guest_count:   int = Field(ge=1, description="Expected guest count.")
    budget_inr:    int = Field(description="Total budget in INR (no commas).")
    rituals:       list[str] = Field(description="Ceremonies planned, e.g. pellikuthuru, snathakam.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
structured = model.with_structured_output(WeddingPlan)

brief = (
    "We're planning Sai Krishna and Pravallika's wedding in Tirupati — a "
    "traditional temple wedding near the Tirumala foothills. Around 400 "
    "guests. Budget is roughly 32 lakhs. We want the pellikuthuru, "
    "snathakam, kashi yatra, and the muhurtham ceremony."
)

result = structured.invoke(f"Extract wedding details from this brief:\n\n{brief}")
print(result.model_dump_json(indent=2))
```

`Literal` types are the cleanest way to constrain to a fixed set — the JSON Schema becomes an enum and the model can't return anything else.

### Schema option B — TypedDict (no Pydantic dependency)

When you just need a plain dict and don't care about validation. 📂 Runnable at [`examples/01_langchain_basics/04_structured_output/03_typeddict.py`](../../examples/01_langchain_basics/04_structured_output/03_typeddict.py):

```python
from dotenv import load_dotenv
from typing import TypedDict
from langchain.chat_models import init_chat_model

load_dotenv()


class TollywoodMeta(TypedDict):
    title:    str
    year:     int
    director: str
    genre:    str


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
structured = model.with_structured_output(TollywoodMeta)

result = structured.invoke(
    "Extract metadata for the film 'Eega' (S. S. Rajamouli, 2012, fantasy revenge thriller)."
)
print(type(result).__name__)  # dict
print(result)
```

Returns a plain `dict`, not a class instance.

### Schema option C — Raw JSON Schema (runtime-built schemas)

When you're generating schemas programmatically. 📂 Runnable at [`examples/01_langchain_basics/04_structured_output/04_json_schema.py`](../../examples/01_langchain_basics/04_structured_output/04_json_schema.py):

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

# A schema you might build at runtime, not write by hand
schema = {
    "title": "FlightFare",
    "type":  "object",
    "properties": {
        "origin":      {"type": "string"},
        "destination": {"type": "string"},
        "fare_inr":    {"type": "integer"},
        "airline":     {"type": "string"},
    },
    "required": ["origin", "destination", "fare_inr", "airline"],
}

model = init_chat_model("openai:gpt-4o-mini", temperature=0)
structured = model.with_structured_output(schema)

result = structured.invoke(
    "From this listing: 'IndiGo 6E-204, HYD → VTZ, 5 Dec, ₹3,420 economy', "
    "extract origin/destination/fare/airline."
)
print(result)
```

**Pick:** Pydantic for almost everything. TypedDict for tiny throwaway use. Raw JSON Schema when schemas are built at runtime.

### Output methods (advanced) — provider differences

`with_structured_output` accepts a `method=` arg. **Supported values differ per provider** — verified from the live library signatures:

**OpenAI** — `ChatOpenAI.with_structured_output(schema, *, method='json_schema', include_raw=False, strict=None, ...)`

| Method | How it works | When to use |
|---|---|---|
| `"json_schema"` *(default)* | Provider's native JSON Schema mode | Most reliable; supports `strict=True` |
| `"function_calling"` | Wraps schema as a tool the model must call | Fallback for older OpenAI models |
| `"json_mode"` | Tells model to return any JSON | Last resort; no schema enforcement |

**Anthropic** — `ChatAnthropic.with_structured_output(schema, *, method='function_calling', include_raw=False, ...)`

| Method | How it works |
|---|---|
| `"function_calling"` *(default)* | Wraps schema as a tool |
| `"json_schema"` | Native JSON Schema (newer Claude models) |

No `json_mode`, no `strict` param on Anthropic.

📂 Runnable at [`examples/01_langchain_basics/04_structured_output/05_methods.py`](../../examples/01_langchain_basics/04_structured_output/05_methods.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

load_dotenv()


class CricketScorecard(BaseModel):
    team_a:     str
    score_a:    str = Field(description="Format like '174/3 (18.0)'")
    team_b:     str
    score_b:    str
    result:     Literal["team_a_won", "team_b_won", "tied", "in_progress"]


# OpenAI — strict mode enforces the schema at decode time
openai = init_chat_model("openai:gpt-4o-mini", temperature=0)
openai_struct = openai.with_structured_output(
    CricketScorecard, method="json_schema", strict=True,
)

result = openai_struct.invoke(
    "Parse: 'SRH 174/3 (18.0) chased down CSK 192/5 (20). SRH won by 7 wickets.'"
)
print("[OpenAI strict]", result.model_dump_json(indent=2))
```

**`strict=True`** is **OpenAI-only**. When supported, the provider enforces the schema at decode time — no hallucinated fields possible. Anthropic ignores it (it isn't even a kwarg there).

### `include_raw=True` — when you also need the AIMessage

📂 Runnable at [`examples/01_langchain_basics/04_structured_output/06_include_raw.py`](../../examples/01_langchain_basics/04_structured_output/06_include_raw.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

load_dotenv()


class StockTick(BaseModel):
    symbol:    str
    ltp_inr:   float = Field(description="Last traded price in INR.")
    change_pct: float


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
structured = model.with_structured_output(StockTick, include_raw=True)

out = structured.invoke(
    "Parse: 'INFY last traded at ₹1,761.20, up 1.4% from yesterday.'"
)

print("Parsed:       ", out["parsed"])           # StockTick instance
print("Raw AIMessage:", out["raw"].content)      # Original LLM output
print("Token usage:  ", out["raw"].usage_metadata)
print("Parsing err:  ", out["parsing_error"])    # None if parsed cleanly
```

### Agent-level: `response_format`

When you want an agent (using tools) to *also* end in a structured shape. 📂 Runnable at [`examples/01_langchain_basics/04_structured_output/07_agent_itinerary.py`](../../examples/01_langchain_basics/04_structured_output/07_agent_itinerary.py):

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def get_train_fare(source: str, dest: str, klass: str = "3A") -> str:
    """Look up Indian Railways fare between two cities."""
    table = {
        ("Visakhapatnam", "Araku", "CC"):  "₹385 (Vistadome)",
        ("Visakhapatnam", "Araku", "2S"):  "₹110",
        ("Hyderabad",     "Araku", "3A"):  "₹1,420",
    }
    return table.get((source, dest, klass), "fare unknown")


class TripItinerary(BaseModel):
    destination:    str
    days:           int = Field(ge=1)
    transport_inr:  int = Field(description="Total transport cost in INR.")
    highlights:     list[str] = Field(description="Top 3 things to do.")


model = init_chat_model("openai:gpt-4o-mini", temperature=0)
agent = create_agent(
    model=model,
    tools=[get_train_fare],
    response_format=TripItinerary,   # ← agent returns this shape
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Plan a 2-day Visakhapatnam-to-Araku trip in the Vistadome coach. Top things to do?"
    }]
})
print("Final structured output:")
print(result["structured_response"].model_dump_json(indent=2))
```

From the [Structured Output page](https://docs.langchain.com/oss/python/langchain/structured-output), `response_format` accepts three things:

- **`ProviderStrategy(schema=..., strict=...)`** — uses provider's native structured output (OpenAI, Anthropic, Gemini, xAI). Fast, exact.
- **`ToolStrategy(schema=..., tool_message_content=..., handle_errors=...)`** — emits the final answer as a tool call the agent recognizes as terminator. Works with any provider.
- **A direct schema** (Pydantic / dataclass / TypedDict / JSON Schema) — LangChain auto-selects the strategy.

Two specific exceptions documented: `StructuredOutputValidationError` and `MultipleStructuredOutputsError`.

### When NOT to use structured output

- **Chat replies.** Just let them be text.
- **Streaming.** Structured output buffers until the schema validates; you lose token-by-token streaming.
- **Long, free-form prose** disguised as a `summary: str` field. JSON encoding is slow for huge string fields.

## Common doubts (FAQ)

**Q: My Pydantic validation errors a lot. Why?**
A: Usually one of:
- vague field names,
- missing `description=` hints,
- schema too complex (deep nesting or many fields).
Simplify or split into two passes.

**Q: Can I use Enum / Literal types?**
A: Yes — `Literal["positive", "negative", "mixed"]` is the cleanest constraint. The JSON Schema becomes an enum.

**Q: Does `temperature=0` matter for structured output?**
A: Yes, very much. Always set it explicitly.

**Q: My response is a dict but I expected a Pydantic instance.**
A: You passed a TypedDict or raw JSON Schema. Switch to `BaseModel` for the typed instance.

**Q: When do I use structured output vs a tool?**
A: Structured output = "shape the *final answer*". A tool = "perform an *action* during the conversation". A classifier returns structured output. A booking system uses tools.

## Cheat sheet

| Task | Code |
|---|---|
| Model-level (default) | `model.with_structured_output(Review)` |
| OpenAI strict mode | `model.with_structured_output(Review, method="json_schema", strict=True)` |
| Anthropic default | `model.with_structured_output(Review)` *(uses function_calling)* |
| Include raw message | `model.with_structured_output(Review, include_raw=True)` |
| Constrain to a fixed set | `field: Literal["a", "b", "c"]` |
| Agent-level | `create_agent(model, tools, response_format=Review)` |
| Agent w/ explicit strategy | `response_format=ToolStrategy(schema=Review)` |

| Provider differences | OpenAI | Anthropic |
|---|---|---|
| Default method | `json_schema` | `function_calling` |
| Available methods | `json_schema`, `function_calling`, `json_mode` | `json_schema`, `function_calling` |
| Supports `strict=True` | ✅ | ❌ |

## Gotchas

1. **`strict=True` is OpenAI-only** at the model level. At the agent level, `ProviderStrategy` accepts a `strict` flag only honored where supported.
2. **Optional fields can confuse the model.** Prefer `field: str | None = None` with a clear description.
3. **`Union` types only work with `ToolStrategy` at the agent level.** At the model level, use `Literal` or a discriminated union.
4. **Streaming + structured output don't mix well.** Pick one. If you need both, stream a plain text reply and do a second structured-output call to extract.
5. **Large `description=` hints blow up prompt cost.** Keep them to one short sentence.

## Resources

- 📖 [Models documentation](https://docs.langchain.com/oss/python/langchain/models) — model-level `with_structured_output`
- 📖 [Structured Output documentation](https://docs.langchain.com/oss/python/langchain/structured-output) — agent-level `response_format`
- 📖 [Pydantic docs](https://docs.pydantic.dev/) — schema definition deep dive
- 🔗 Related notes:
  - [Models](01_models.md) — the underlying chat model
  - [Tools](03_tools.md) — when to use a tool vs structured output
- 🐙 [`langchain.agents.structured_output` source](https://github.com/langchain-ai/langchain/tree/master/libs/langchain/langchain/agents)
- 🎓 [LangChain Academy — Extraction with structured output](https://academy.langchain.com/)
