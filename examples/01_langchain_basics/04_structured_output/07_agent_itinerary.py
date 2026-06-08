from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_train_fare(source: str, dest: str, klass: str = "3A") -> str:
    """Look up Indian Railways fare between two cities."""
    table = {
        ("Visakhapatnam", "Araku", "CC"):  "INR 385 (Vistadome)",
        ("Visakhapatnam", "Araku", "2S"):  "INR 110",
        ("Hyderabad",     "Araku", "3A"):  "INR 1,420",
    }
    return table.get((source, dest, klass), "fare unknown")


# Pydantic schema -> JSON Schema the model fills in
class TripItinerary(BaseModel):
    destination:    str
    days:           int = Field(ge=1)
    transport_inr:  int = Field(description="Total transport cost in INR.")
    highlights:     list[str] = Field(description="Top 3 things to do.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(
    model=model,
    tools=[get_train_fare],
    response_format=TripItinerary,
)

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Plan a 2-day Visakhapatnam-to-Araku trip in the Vistadome coach. Top things to do?"
    }]
})
print("Final structured output:")
print(result["structured_response"].model_dump_json(indent=2))
