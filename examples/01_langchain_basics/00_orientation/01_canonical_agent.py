from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_pnr_status(pnr_number: str) -> str:
    """Get the booking status of an Indian Railways PNR.

    Args:
        pnr_number: 10-digit PNR number from the ticket.
    """
    table = {
        "8527419630": "CNF · Coach S5 · Berth 32 · Vijayawada (BZA) -> Tirupati (TPTY) · 22:05",
        "1234567890": "RAC 7 · Class SL · Visakhapatnam (VSKP) -> Secunderabad (SC) · 19:50",
    }
    return table.get(pnr_number, f"No booking found for PNR {pnr_number}.")


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_pnr_status])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{"role": "user", "content": "Check PNR 8527419630 for me"}]
})
print(result["messages"][-1].content)
