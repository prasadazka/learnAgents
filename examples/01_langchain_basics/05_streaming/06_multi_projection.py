from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_movie_rating(title: str) -> str:
    """Get IMDb rating for a Tollywood film."""
    ratings = {"RRR": "7.8", "Eega": "7.7", "Jersey": "8.4", "Arjun Reddy": "8.0"}
    return ratings.get(title, "unknown")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_movie_rating])

# v3 projection-based event stream (typed sub-streams: messages, tool_calls, values, ...)
stream = agent.stream_events(
    {"messages": [{"role": "user",
                   "content": "Compare ratings of RRR, Eega, and Jersey."}]},
    version="v3",
)

for name, item in stream.interleave("messages", "tool_calls", "values"):
    if name == "messages":
        print(item.text, end="", flush=True)
    elif name == "tool_calls":
        print(f"\n[tool] {item}")
    elif name == "values":
        print(f"\n[state] turn complete, {len(item.get('messages', []))} msgs")
