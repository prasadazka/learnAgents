from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

prompt = (
    "A Hyderabad-to-Vizag Vande Bharat ticket costs INR 1,250 in CC. "
    "If a group of 7 books together with a 5% group discount, what's "
    "the total fare? Show your reasoning step by step."
)
# blocking one-shot call -> AIMessage
response = model.invoke(prompt)

print("=== content (raw) ===")
print(response.content)

print("\n=== content_blocks (normalized) ===")
for block in response.content_blocks:
    print(f"[{block['type']}]", block.get("text", block))
