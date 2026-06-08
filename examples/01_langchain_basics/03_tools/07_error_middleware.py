from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_stock_price(symbol: str) -> str:
    """Get last traded price for an NSE-listed stock by symbol.

    Args:
        symbol: NSE symbol like 'RELIANCE', 'TCS', 'INFY'.
    """
    prices = {"RELIANCE": "INR 2,847.30", "TCS": "INR 4,082.55", "INFY": "INR 1,761.20"}
    if symbol not in prices:
        raise KeyError(f"Symbol {symbol!r} not found in NSE feed")
    return prices[symbol]


# middleware: wraps every tool call (retry / error-handling / logging)
@wrap_tool_call
def handle_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: {e}. Try a different symbol or ask the user to confirm.",
            tool_call_id=request.tool_call["id"],
        )


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(
    model=model,
    tools=[get_stock_price],
    middleware=[handle_errors],
)

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the price of HDFCBANK and INFY?"}]
})
print(result["messages"][-1].content)
