from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

class_msgs = [
    SystemMessage("Reply in one line."),
    HumanMessage("Best filter coffee spot in Hyderabad?"),
]
print("Class form:", model.invoke(class_msgs).content)

dict_msgs = [
    {"role": "system", "content": "Reply in one line."},
    {"role": "user",   "content": "Best filter coffee spot in Visakhapatnam?"},
]
print("Dict form: ", model.invoke(dict_msgs).content)
