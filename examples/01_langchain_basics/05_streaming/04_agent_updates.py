from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def search_recipes(dish: str) -> str:
    """Search a recipe database for an Andhra/Telangana dish.

    Args:
        dish: Name of the dish, e.g. 'pesarattu', 'gongura pachadi'.
    """
    recipes = {
        "pesarattu":          "Whole green gram batter, ginger-green chilli paste, onions, ghee, dosa tava.",
        "gongura pachadi":    "Sorrel leaves, red chillies, tamarind, garlic, sesame oil tempering.",
        "hyderabadi biryani": "Basmati rice, mutton, kachhi style dum, mint, saffron, fried onions.",
    }
    return recipes.get(dish.lower(), f"No recipe for {dish}.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[search_recipes])

config = {"configurable": {"thread_id": "demo-1"}}

print("--- stream_mode='updates' ---")
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Recipe for pesarattu?"}]},
    config=config,
    stream_mode="updates",
    version="v2",
):
    if chunk["type"] == "updates":
        for step, data in chunk["data"].items():
            print(f"  [{step}]", str(data)[:100], "...")
