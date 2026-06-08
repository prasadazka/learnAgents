from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# Pydantic schema -> JSON Schema the model fills in
class TrainBooking(BaseModel):
    source_code: str = Field(description="Source station code, e.g. 'BZA' (Vijayawada), 'SC' (Secunderabad)")
    dest_code:   str = Field(description="Destination station code, e.g. 'TPTY' (Tirupati), 'VSKP' (Visakhapatnam)")
    travel_date: str = Field(description="Date of travel in YYYY-MM-DD format")
    travel_class: str = Field(
        default="3A",
        description="Coach class: 1A, 2A, 3A, SL, CC, 2S",
    )


# Pydantic args_schema -> richer per-field descriptions + validation
@tool(args_schema=TrainBooking)
def book_train_ticket(source_code: str, dest_code: str, travel_date: str, travel_class: str = "3A") -> str:
    """Book an Indian Railways ticket between two stations."""
    pnr = f"PNR{abs(hash((source_code, dest_code, travel_date))) % 10**10:010d}"
    return (
        f"Booking confirmed!\n"
        f"  PNR:    {pnr}\n"
        f"  Route:  {source_code} -> {dest_code}\n"
        f"  Date:   {travel_date}\n"
        f"  Class:  {travel_class}"
    )


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# create_agent: tools + middleware + checkpointer all passed as kwargs
agent = create_agent(model=model, tools=[book_train_ticket])

# run the agent loop (model <-> tools) until no more tool calls
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Book me Vijayawada (BZA) to Tirupati (TPTY) on 15 December 2026 in 2A"
    }]
})
print(result["messages"][-1].content)
