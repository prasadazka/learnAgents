from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

# the conversation tape — model reads this whole list on every call
messages = [
    SystemMessage(
        "You are an Araku Valley travel planner. "
        "Reply in 2-3 short bullet points. Use INR for any prices."
    ),
    HumanMessage(
        "I have 2 days from Visakhapatnam in December. "
        "I like coffee plantations and tribal culture. What should I do?"
    ),
]

# blocking one-shot call -> AIMessage
response = model.invoke(messages)
print(response.content)
