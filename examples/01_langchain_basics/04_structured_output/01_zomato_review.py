from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# Pydantic schema -> JSON Schema the model fills in
class ZomatoReview(BaseModel):
    sentiment: Literal["positive", "negative", "mixed"] = Field(
        description="Overall sentiment of the review."
    )
    rating:    int = Field(ge=1, le=5, description="Star rating 1-5.")
    keywords:  list[str] = Field(description="Key dishes or aspects mentioned.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema (Pydantic / TypedDict / JSON Schema)
structured = model.with_structured_output(ZomatoReview)

review = (
    "Went to Paradise in Banjara Hills last Sunday. The mutton biryani was "
    "absolutely on point - perfectly cooked rice and tender meat. "
    "Service was a bit slow but staff was polite. Would go again."
)

result = structured.invoke(f"Classify this restaurant review:\n\n{review}")
print(type(result).__name__)
print("Sentiment:", result.sentiment)
print("Rating:   ", result.rating)
print("Keywords: ", result.keywords)
