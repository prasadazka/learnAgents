from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_aqi(city: str) -> dict:
    """Get current Air Quality Index reading for an Andhra/Telangana city.

    Args:
        city: City name, e.g. "Hyderabad", "Visakhapatnam".
    """
    readings = {
        "hyderabad":     {"aqi": 156, "pm25": 78, "category": "Unhealthy"},
        "visakhapatnam": {"aqi": 88,  "pm25": 34, "category": "Moderate"},
        "vijayawada":    {"aqi": 112, "pm25": 46, "category": "Moderate"},
        "tirupati":      {"aqi": 72,  "pm25": 28, "category": "Satisfactory"},
    }
    return readings.get(city.lower(), {"error": f"No data for {city}"})


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_aqi])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{"role": "user", "content": "How is the air in Hyderabad today? Should I go for a run?"}]
})
print(result["messages"][-1].content)
