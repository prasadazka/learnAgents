from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def search_restaurants(city: str, cuisine: str = "any", min_rating: float = 4.0) -> str:
    """Search restaurants in an Andhra/Telangana city by cuisine and minimum rating.

    Args:
        city: City name, e.g. "Hyderabad", "Visakhapatnam".
        cuisine: Cuisine filter, e.g. "andhra meals", "biryani". Default "any".
        min_rating: Minimum star rating out of 5. Default 4.0.
    """
    results = {
        ("hyderabad",     "biryani"):      "Paradise (4.3), Bawarchi (4.4), Shah Ghouse (4.5)",
        ("visakhapatnam", "seafood"):      "Dharani (4.4), Sea Inn (4.2), Sai Priya (4.3)",
        ("vijayawada",    "andhra meals"): "Babai Hotel (4.4), Minerva Coffee Shop (4.2), RR Durbar (4.5)",
        ("guntur",        "biryani"):      "Bawarchi Guntur (4.3), Pakwaan (4.2)",
    }
    key = (city.lower(), cuisine.lower())
    return results.get(key, f"No results for {cuisine} in {city} at {min_rating}+ rating.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[search_restaurants])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{"role": "user", "content": "Find me top biryani spots in Hyderabad"}]
})
print(result["messages"][-1].content)
