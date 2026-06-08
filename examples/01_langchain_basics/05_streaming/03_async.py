import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)


async def main():
    # async streaming — same shape as stream(), a-prefixed
    async for chunk in model.astream("Tell a 3-line Ugadi story for kids."):
        print(chunk.content, end="", flush=True)
    print()


# drive the async main() from the sync entry point
asyncio.run(main())
