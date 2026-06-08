from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# Pydantic schema -> JSON Schema the model fills in
class StockTick(BaseModel):
    symbol:    str
    ltp_inr:   float = Field(description="Last traded price in INR.")
    change_pct: float


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema (Pydantic / TypedDict / JSON Schema)
structured = model.with_structured_output(StockTick, include_raw=True)

out = structured.invoke(
    "Parse: 'INFY last traded at INR 1,761.20, up 1.4% from yesterday.'"
)

print("Parsed:       ", out["parsed"])
print("Raw AIMessage:", out["raw"].content)
print("Token usage:  ", out["raw"].usage_metadata)
print("Parsing err:  ", out["parsing_error"])
