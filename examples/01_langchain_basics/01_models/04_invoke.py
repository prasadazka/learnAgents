from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

prompt = (
    "I'm visiting Tirupati for the first time. Suggest one must-do at the "
    "Tirumala temple and one nearby spot to visit on the way down. "
    "One line each."
)
# blocking one-shot call -> AIMessage
response = model.invoke(prompt)
print(response.content)
