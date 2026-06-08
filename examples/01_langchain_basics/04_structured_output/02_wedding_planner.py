from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# Pydantic schema -> JSON Schema the model fills in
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


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema (Pydantic / TypedDict / JSON Schema)
structured = model.with_structured_output(WeddingPlan)

brief = (
    "We're planning Sai Krishna and Pravallika's wedding in Tirupati - a "
    "traditional temple wedding near the Tirumala foothills. Around 400 "
    "guests. Budget is roughly 32 lakhs. We want the pellikuthuru, "
    "snathakam, kashi yatra, and the muhurtham ceremony."
)

result = structured.invoke(f"Extract wedding details from this brief:\n\n{brief}")
print(result.model_dump_json(indent=2))
