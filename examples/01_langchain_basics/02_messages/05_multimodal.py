import base64
import httpx
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

# OpenAI's vision endpoint cannot fetch from some image hosts (Wikimedia blocks it).
# Workaround: download the image ourselves and pass it as a base64 data URL.
# This pattern is robust to any image source.
img_url = "https://images.pexels.com/photos/7625056/pexels-photo-7625056.jpeg"
img_bytes = httpx.get(img_url, follow_redirects=True, timeout=20.0).content
img_b64 = base64.b64encode(img_bytes).decode()
data_url = f"data:image/jpeg;base64,{img_b64}"

msg = HumanMessage(content=[
    {"type": "text",      "text": "Which Indian dish is this? Reply in one line."},
    {"type": "image_url", "image_url": {"url": data_url}},
])

# blocking one-shot call -> AIMessage
response = model.invoke([msg])
print(response.content)
