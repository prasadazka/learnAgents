from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

full = None
# stream tokens as they arrive (chat-UI feel)
for chunk in model.stream("Write a 4-line English poem about Visakhapatnam beach in October."):
    print(chunk.content, end="", flush=True)
    full = chunk if full is None else full + chunk

print("\n\n--- Reassembled ---")
print(full.content)
print("\nUsage:", full.usage_metadata)
