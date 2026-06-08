from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_movie_info(film_name: str) -> str:
    """Get release year, director and IMDb rating for a Tollywood film by name.

    Args:
        film_name: Title of the film, e.g. "RRR" or "Eega".
    """
    catalog = {
        "rrr":                     "2022 · S. S. Rajamouli · 7.8",
        "eega":                    "2012 · S. S. Rajamouli · 7.7",
        "baahubali":               "2015 · S. S. Rajamouli · 8.0",
        "arjun reddy":             "2017 · Sandeep Reddy Vanga · 8.0",
        "jersey":                  "2019 · Gowtam Tinnanuri · 8.4",
        "pushpa":                  "2021 · Sukumar · 7.6",
        "ala vaikunthapurramuloo": "2020 · Trivikram Srinivas · 7.3",
    }
    return catalog.get(film_name.lower(), f"No record found for {film_name!r}.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_movie_info])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{"role": "user", "content": "Tell me about Eega and Jersey."}]
})
print(result["messages"][-1].content)
