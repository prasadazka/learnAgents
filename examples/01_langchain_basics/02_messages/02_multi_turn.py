from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# moderate temperature -> a little creativity for prose
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)

# the conversation tape — model reads this whole list on every call
messages = [
    SystemMessage("You are an Araku Valley travel planner. 2-3 bullets per reply."),
    HumanMessage("2 days from Visakhapatnam in December, coffee plantations and tribal culture."),
]
# blocking one-shot call -> AIMessage
first = model.invoke(messages)
print("Turn 1:", first.content, "\n")

messages.append(first)
messages.append(HumanMessage("Add half a day to see the Borra Caves on the way back."))
# blocking one-shot call -> AIMessage
second = model.invoke(messages)
print("Turn 2:", second.content)
