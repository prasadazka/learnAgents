from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()

PROVIDER_STR = "openai:gpt-4o-mini"
# PROVIDER_STR = "anthropic:claude-haiku-4-5-20251001"
# PROVIDER_STR = "google_genai:gemini-2.5-flash-lite"

# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model(PROVIDER_STR, temperature=0)
# blocking one-shot call -> AIMessage
response = model.invoke("Which river flows through Vijayawada?")
print(f"[{PROVIDER_STR}] {response.content}")
