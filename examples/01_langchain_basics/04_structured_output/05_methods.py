from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()


# Pydantic schema -> JSON Schema the model fills in
class CricketScorecard(BaseModel):
    team_a:     str
    score_a:    str = Field(description="Format like '174/3 (18.0)'")
    team_b:     str
    score_b:    str
    result:     Literal["team_a_won", "team_b_won", "tied", "in_progress"]


# temperature=0 -> deterministic (best default for classification + tool calls)
openai = init_chat_model("openai:gpt-4o-mini", temperature=0)
# constrain output to a typed schema
openai_struct = openai.with_structured_output(
    CricketScorecard, method="json_schema", strict=True,
)

result = openai_struct.invoke(
    "Parse: 'SRH 174/3 (18.0) chased down CSK 192/5 (20). SRH won by 7 wickets.'"
)
print("[OpenAI strict]", result.model_dump_json(indent=2))
