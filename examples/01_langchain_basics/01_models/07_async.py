import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)


async def main():
    # async one-shot (use inside FastAPI / any event loop)
    response = await model.ainvoke(
        "Name three players from the Sunrisers Hyderabad current squad, comma-separated."
    )
    print(response.content)


# drive the async main() from the sync entry point
asyncio.run(main())
