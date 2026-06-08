from dotenv import load_dotenv
from typing import TypedDict
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# TypedDict -> returns plain dict (no validation)
class TollywoodMeta(TypedDict):
    title:    str
    year:     int
    director: str
    genre:    str


# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema (Pydantic / TypedDict / JSON Schema)
structured = model.with_structured_output(TollywoodMeta)

result = structured.invoke(
    "Extract metadata for the film 'Eega' (S. S. Rajamouli, 2012, fantasy revenge thriller)."
)
print(type(result).__name__)
print(result)
