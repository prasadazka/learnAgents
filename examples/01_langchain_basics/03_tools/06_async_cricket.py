import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# @tool: docstring -> model-facing description; type hints -> args schema
@tool
async def get_live_score(match_id: str) -> str:
    """Get live score for an ongoing IPL match.

    Args:
        match_id: Cricbuzz-style match id, e.g. 'SRH_vs_CSK_2026_42'.
    """
    await asyncio.sleep(0.2)
    return f"[{match_id}] SRH 174/3 (18.0) chasing CSK 192/5 (20). 18 needed off 12."


async def main() -> None:
    # temperature=0 -> deterministic (best default for classification + tool calls)
    model = init_chat_model("openai:gpt-4o-mini", temperature=0)
    # create_agent: tools + middleware + checkpointer all passed as kwargs
    agent = create_agent(model=model, tools=[get_live_score])

    # async agent run — required when any tool or middleware is async
    result = await agent.ainvoke({
        "messages": [{"role": "user", "content": "Live score for SRH_vs_CSK_2026_42?"}]
    })
    print(result["messages"][-1].content)


# drive the async main() from the sync entry point
asyncio.run(main())
