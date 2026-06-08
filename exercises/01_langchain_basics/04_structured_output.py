"""Structured Output — Build a wedding-brief intake pipeline.

This single exercise covers every subtopic from the Structured Output note:

  - Pydantic BaseModel with Literal + Field validators
  - TypedDict (returns a plain dict, not a class instance)
  - Raw JSON Schema (programmatic schemas at runtime)
  - method='json_schema' + strict=True (OpenAI-only)
  - include_raw=True (get both parsed + raw AIMessage)
  - Agent-level response_format (Pydantic class direct, or ToolStrategy/ProviderStrategy)

THE TASK

Build a 4-part wedding-brief intake pipeline. The user gives a free-text
brief; you extract structured data at three levels of strictness, and
finally run an agent that uses a tool AND returns a typed reply.

  Part 1: Pydantic + Literal + strict=True            (the gold-standard)
  Part 2: include_raw=True                             (parsed + token cost)
  Part 3: TypedDict + JSON schema                      (lightweight options)
  Part 4: Agent with a venue_finder tool + response_format
"""

# ===== SOLUTION =====
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, TypedDict
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

BRIEF = (
    "We're planning Sai Krishna and Pravallika's wedding in Tirupati - "
    "traditional temple wedding near the Tirumala foothills. About 400 "
    "guests. Budget is roughly 32 lakhs. We want pellikuthuru, snathakam, "
    "kashi yatra, and the muhurtham ceremony."
)


# --- Part 1: Pydantic + Literal + strict=True -----------------------------
# Pydantic + Literal narrows the venue_type to a closed enum. strict=True
# (OpenAI-only) makes the provider enforce the schema at decode time — no
# hallucinated fields possible.
class WeddingPlan(BaseModel):
    bride_name:   str = Field(description="Bride's name.")
    groom_name:   str = Field(description="Groom's name.")
    venue_city:   str = Field(description="Wedding city.")
    venue_type:   Literal["kalyana_mandapam", "destination", "farmhouse",
                          "temple"] = Field(description="Type of venue.")
    guest_count:  int = Field(ge=1, description="Expected guest count.")
    budget_inr:   int = Field(description="Budget in INR (no commas).")
    rituals:      list[str] = Field(description="Ceremonies planned.")


structured = model.with_structured_output(
    WeddingPlan,
    method="json_schema",    # OpenAI's native JSON Schema mode
    strict=True,             # OpenAI-only; ignored on Anthropic
)

plan = structured.invoke(f"Extract wedding details from this brief:\n\n{BRIEF}")
print("[Part 1: strict Pydantic]")
print(plan.model_dump_json(indent=2), "\n")


# --- Part 2: include_raw=True ---------------------------------------------
# Wraps the same schema but also returns the raw AIMessage. Use this when
# you need token-usage stats, the model's reasoning blocks, or tool_calls
# alongside the parsed object.
structured_with_raw = model.with_structured_output(WeddingPlan, include_raw=True)
out = structured_with_raw.invoke(f"Extract wedding details:\n\n{BRIEF}")

print("[Part 2: include_raw=True]")
print(f"  parsed.guest_count = {out['parsed'].guest_count}")
print(f"  token usage        = {out['raw'].usage_metadata}")
print(f"  parsing_error      = {out['parsing_error']}")
print()


# --- Part 3: TypedDict + raw JSON Schema ----------------------------------
# Two lightweight alternatives to Pydantic.
#
# (a) TypedDict: no validation, returns a plain dict. Quick & dirty.
class WeddingMinimal(TypedDict):
    bride_name: str
    groom_name: str
    venue_city: str


typed = model.with_structured_output(WeddingMinimal)
mini = typed.invoke(f"Names and city only:\n\n{BRIEF}")
print(f"[Part 3a: TypedDict] -> {type(mini).__name__} {mini}")

# (b) Raw JSON Schema: useful when you're building schemas programmatically
#     at runtime instead of writing classes by hand.
runtime_schema = {
    "title": "WeddingSummary",
    "type":  "object",
    "properties": {
        "couple":     {"type": "string"},
        "guest_count": {"type": "integer"},
        "budget_lakhs": {"type": "number"},
    },
    "required": ["couple", "guest_count", "budget_lakhs"],
}
js = model.with_structured_output(runtime_schema)
summary = js.invoke(f"Summarise:\n\n{BRIEF}")
print(f"[Part 3b: raw JSON Schema] -> {summary}\n")


# --- Part 4: Agent-level response_format ----------------------------------
# Same idea, one layer up. The AGENT runs (potentially calling tools), and
# whatever it produces at the end gets parsed into your schema.
@tool
def find_venue(city: str, venue_type: str) -> str:
    """Look up wedding venues by city and type."""
    catalog = {
        ("Tirupati", "temple"):    "Tirumala Kalyana Vedika, Padmavathi Kalyana Mandapam",
        ("Tirupati", "kalyana_mandapam"): "Sri Padmavathi Convention Hall",
        ("Vijayawada", "kalyana_mandapam"): "Krishnaveni Convention Hall",
    }
    return catalog.get((city, venue_type), "no listings found")


class VenuePick(BaseModel):
    city:          str
    venue_type:    Literal["kalyana_mandapam", "destination", "farmhouse", "temple"]
    shortlist:     list[str] = Field(description="Suggested venues from the tool.")
    rationale:     str       = Field(description="One sentence on why these match.")


agent = create_agent(
    model=model,
    tools=[find_venue],
    response_format=VenuePick,   # passing the class directly auto-picks a strategy
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": f"From this brief, shortlist venues:\n\n{BRIEF}",
    }],
})
print("[Part 4: agent-level response_format]")
print(result["structured_response"].model_dump_json(indent=2))

# Why this exercise covers the topic:
#   * Part 1 uses the gold-standard model-level pattern: Pydantic +
#     Literal + method="json_schema" + strict=True.
#   * Part 2 toggles include_raw=True to also surface usage_metadata,
#     parsing errors, and the raw message.
#   * Part 3 contrasts TypedDict (no validation) and raw JSON Schema
#     (runtime-built) as lightweight alternatives.
#   * Part 4 moves up to the agent layer: the same Pydantic class becomes
#     `response_format`, and the agent's final answer is parsed into it.
#   * Provider differences are real: strict=True is OpenAI-only. The note
#     and cheat sheet remind you which methods belong to which provider.
