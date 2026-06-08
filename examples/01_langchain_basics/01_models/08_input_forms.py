from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

# blocking one-shot call -> AIMessage
r1 = model.invoke("Name one place I should visit in Visakhapatnam.")
# blocking one-shot call -> AIMessage
r2 = model.invoke([{"role": "user", "content": "Name one place I should visit in Visakhapatnam."}])
# blocking one-shot call -> AIMessage
r3 = model.invoke([HumanMessage(content="Name one place I should visit in Visakhapatnam.")])

for r in (r1, r2, r3):
    print(r.content)
