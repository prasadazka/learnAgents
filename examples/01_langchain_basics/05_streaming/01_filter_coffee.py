from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

prompt = (
    "Write the step-by-step recipe for South Indian filter coffee for 2 cups, "
    "in 6 short numbered steps. Use chicory blend, dabara tumbler set, milk, "
    "and palm sugar."
)

# stream tokens as they arrive (chat-UI feel)
for chunk in model.stream(prompt):
    print(chunk.content, end="", flush=True)
print()
