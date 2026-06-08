import time
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load .env: API keys + LANGSMITH_* config
load_dotenv()
# temperature=0 -> deterministic (best default for classification + tool calls)
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

questions = [
    "District headquarters of Anantapur district?",
    "District headquarters of East Godavari district?",
    "District headquarters of Chittoor district?",
    "District headquarters of Krishna district?",
    "District headquarters of Visakhapatnam district?",
]

t0 = time.perf_counter()
# N prompts fired in parallel; results returned in input order
answers = model.batch(questions)
elapsed = time.perf_counter() - t0

for q, a in zip(questions, answers):
    print(f"{q:50s} -> {a.content.strip()}")
print(f"\n({len(questions)} calls in {elapsed:.2f}s)")
