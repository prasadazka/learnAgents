from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.6)

prompt = (
    "Write a short 4-line English poem about Araku Valley at sunrise - "
    "coffee plantations, mist, the toy train."
)

print("Streaming...\n")
# stream tokens as they arrive (chat-UI feel)
for chunk in model.stream(prompt):
    print(chunk.content, end="", flush=True)
print()
