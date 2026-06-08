from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()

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

# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema (Pydantic / TypedDict / JSON Schema)
structured = model.with_structured_output(schema)

result = structured.invoke(
    "From this listing: 'IndiGo 6E-204, HYD -> VTZ, 5 Dec, INR 3,420 economy', "
    "extract origin/destination/fare/airline."
)
print(result)
