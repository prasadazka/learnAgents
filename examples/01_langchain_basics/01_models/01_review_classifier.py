from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()

# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

review = (
    "Pushpa Part 2 was a wild ride. Allu Arjun's screen presence is unreal "
    "and the action set pieces hit hard. Story dragged a bit in the middle "
    "but the climax made up for it. Definitely worth a theatre watch."
)
prompt = (
    "Classify this Tollywood movie review as POSITIVE, NEGATIVE, or MIXED. "
    f"Reply with only one word.\n\nReview: {review}"
)

# blocking one-shot call -> AIMessage
response = model.invoke(prompt)
print(response.content)
print(response.usage_metadata)
