from dataclasses import dataclass
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


@dataclass
class UserContext:
    user_id: str
    preferred_payment: str


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
def get_recent_orders(runtime: ToolRuntime) -> str:
    """Get the current user's last 3 Flipkart orders."""
    user_id = runtime.context.user_id

    fake_db = {
        "u_8821": [
            "Boat Rockerz 450 (Black)  · INR 1,499 · Delivered",
            "Prestige Iron · INR 1,249 · Out for delivery",
            "Mi Power Bank 20000mAh · INR 1,799 · Cancelled",
        ],
    }
    orders = fake_db.get(user_id, [])
    return "\n".join(orders) or f"No orders for user {user_id}."


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[get_recent_orders])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Show me my recent orders"}]},
    context=UserContext(user_id="u_8821", preferred_payment="UPI"),
)
print(result["messages"][-1].content)
