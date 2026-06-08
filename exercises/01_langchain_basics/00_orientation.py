"""Orientation — Migrate a 0.x mini-app to 1.x.

This single exercise touches every subtopic from the orientation note:

  - init_chat_model   (replaces ChatOpenAI(...))
  - @tool decorator   (replaces Tool(name=..., func=..., description=...))
  - create_agent      (replaces AgentExecutor / initialize_agent)
  - checkpointer      (replaces ConversationBufferMemory)
  - dict messages     (replaces HumanMessage everywhere)

THE LEGACY 0.x SCRIPT (do NOT run — it uses removed/legacy APIs):

    from langchain.chat_models import ChatOpenAI
    from langchain.agents import initialize_agent, AgentType
    from langchain.tools import Tool
    from langchain.memory import ConversationBufferMemory

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    memory = ConversationBufferMemory(memory_key="chat_history",
                                      return_messages=True)

    def get_pincode(city: str) -> str:
        return {"Vijayawada": "520001", "Tirupati": "517501",
                "Visakhapatnam": "530001"}.get(city, "unknown")

    tool = Tool(name="get_pincode", func=get_pincode,
                description="Get the postal pincode of a city.")
    agent = initialize_agent([tool], llm,
                             agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
                             memory=memory)

    print(agent.run("What's the pincode of Tirupati?"))
    print(agent.run("And Vijayawada?"))
    print(agent.run("List the pincodes I asked about so far."))

GOAL
  - Rewrite this in 1.x.
  - All three turns should work, and the third should mention both
    Tirupati's pincode (517501) and Vijayawada's (520001).
"""

# ===== SOLUTION =====
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


# --- 1. Tool ---------------------------------------------------------------
# 0.x:  Tool(name="get_pincode", func=..., description="...")
# 1.x:  @tool decorator. The docstring's first line becomes the
#       model-facing description; the type hint defines the args schema.
@tool
def get_pincode(city: str) -> str:
    """Get the postal pincode of an Andhra Pradesh city."""
    return {
        "Vijayawada": "520001",
        "Tirupati": "517501",
        "Visakhapatnam": "530001",
    }.get(city, "unknown")


# --- 2. Model -------------------------------------------------------------
# 0.x:  ChatOpenAI(model="gpt-4o-mini", temperature=0)
# 1.x:  init_chat_model with provider-prefixed string. One factory,
#       every provider — swap "openai:..." for "anthropic:..." to change.
model = init_chat_model("openai:gpt-4o-mini", temperature=0)


# --- 3. Agent + Memory ----------------------------------------------------
# 0.x:  ConversationBufferMemory + initialize_agent(memory=...)
# 1.x:  Pass checkpointer to create_agent. Memory becomes state that
#       gets persisted per-thread.
agent = create_agent(
    model=model,
    tools=[get_pincode],
    checkpointer=InMemorySaver(),     # use SqliteSaver / PostgresSaver in prod
)

# --- 4. Three-turn conversation -------------------------------------------
# Same thread_id across the loop -> agent remembers prior messages.
config = {"configurable": {"thread_id": "user-42"}}

questions = [
    "What's the pincode of Tirupati?",
    "And Vijayawada?",
    "List the pincodes I asked about so far, comma-separated.",
]

for q in questions:
    # 0.x:  agent.run("text") -> returns plain str
    # 1.x:  agent.invoke({"messages": [{"role":"user","content":"text"}]})
    #       -> returns dict; final reply is result["messages"][-1].content
    result = agent.invoke(
        {"messages": [{"role": "user", "content": q}]},
        config=config,
    )
    print(f"Q: {q}")
    print(f"A: {result['messages'][-1].content}\n")

# Migration summary (the table to remember):
#
#   0.x concept                     ->   1.x replacement
#   --------------------------------------------------------------------
#   ChatOpenAI(model="...")              init_chat_model("openai:...")
#   Tool(name, func, description)        @tool decorator (docstring=description)
#   AgentExecutor / initialize_agent     create_agent(model, tools, ...)
#   ConversationBufferMemory             checkpointer=InMemorySaver() + thread_id
#   HumanMessage(content="...")          dict OR class form (both accepted)
#   agent.run("text") -> str             agent.invoke({"messages":[...]}) -> dict
#
# Everything else (Streaming, structured output, tool_calls, etc.) is built
# on top of these five primitives.
