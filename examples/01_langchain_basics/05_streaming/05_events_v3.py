from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_train_fare(source_code: str, dest_code: str, klass: str = "3A") -> str:
    """Get the current IRCTC fare between two stations.

    Args:
        source_code: Source station code (e.g. 'BZA' for Vijayawada).
        dest_code:   Destination station code (e.g. 'TPTY' for Tirupati).
        klass:       Coach class. Default '3A'.
    """
    table = {
        ("BZA",  "TPTY", "3A"):  "INR 1,285",
        ("BZA",  "TPTY", "SL"):  "INR 420",
        ("SC",   "VSKP", "3A"):  "INR 1,790",
        ("VSKP", "ARK",  "CC"):  "INR 385",
    }
    return table.get((source_code, dest_code, klass), "fare unknown")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_train_fare])

# v3 projection-based event stream (typed sub-streams: messages, tool_calls, values, ...)
stream = agent.stream_events(
    {"messages": [{"role": "user",
                   "content": "What's the 3A fare from BZA to TPTY?"}]},
    version="v3",
)

print("--- text tokens ---")
for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)
print()
