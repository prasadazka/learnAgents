from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def search_trains(source_station: str, dest_station: str) -> str:
    """Search Indian Railways trains between two stations on tomorrow's date.

    Args:
        source_station: Station code, e.g. 'BZA' for Vijayawada.
        dest_station: Station code, e.g. 'TPTY' for Tirupati.
    """
    return (
        f"Trains {source_station} -> {dest_station} tomorrow:\n"
        "- 12734 Narayanadri Express · 18:20 -> 04:55 · INR 2,150 (3A)\n"
        "- 22701 Vande Bharat Express · 06:00 -> 13:30 · INR 1,985 (CC)"
    )


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# attach tools to model -> AIMessage may carry .tool_calls
model_with_tools = model.bind_tools([search_trains])

# the conversation tape — model reads this whole list on every call
messages = [HumanMessage("Find me Vijayawada to Tirupati trains tomorrow")]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

print("=== AI's tool call ===")
for tc in ai_msg.tool_calls:
    print(tc["name"], tc["args"], tc["id"])

for tc in ai_msg.tool_calls:
    result = search_trains.invoke(tc["args"])
    messages.append(ToolMessage(
        content=result,
        tool_call_id=tc["id"],
        name=tc["name"],
    ))

final = model_with_tools.invoke(messages)
print("\n=== Final reply ===")
print(final.content)
