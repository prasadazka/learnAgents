from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load .env: API keys + LANGSMITH_* config
load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    frequency_penalty=0.5,
    presence_penalty=0.3,
)

# blocking one-shot call -> AIMessage
response = model.invoke("Write one threatening line a Tollywood villain might say to the hero.")
print(response.content)
