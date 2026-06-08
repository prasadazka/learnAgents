"""Models — Build a Tollywood Movie Analyzer that exercises every model API.

This single exercise covers every subtopic from the Models note:

  - init_chat_model       (provider-prefixed factory)
  - Direct class import   (ChatOpenAI with provider-specific kwargs)
  - Common params         (temperature, max_tokens)
  - 4 invocation modes    (invoke, stream, batch, ainvoke)
  - 3 input forms         (plain str, dict, class)

THE TASK

Build a small Tollywood movie analyzer that, for the films
[RRR, Eega, Jersey, Baahubali, Pushpa]:

  Part 1: invoke      -> classify a single review as POS/NEG/MIXED
  Part 2: stream      -> stream a short pitch for ONE film, token-by-token
  Part 3: batch       -> ask all 5 films "is this rewatchable?" in parallel
  Part 4: ainvoke     -> async one-shot summary across all results
  Part 5: input forms -> demonstrate string / dict / class forms produce
                         the same answer

All using init_chat_model. One Part also drops to direct ChatOpenAI to
show provider-specific params.
"""

# ===== SOLUTION =====
import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_openai import ChatOpenAI            # direct class import

load_dotenv()

MOVIES = ["RRR", "Eega", "Jersey", "Baahubali", "Pushpa"]


# --- Part 1: invoke + common params ---------------------------------------
# Built via the recommended init_chat_model factory.
# temperature=0 because we want deterministic classification.
# max_tokens=256 — generous enough for a short pitch in Part 2, still a
# safety cap against runaway responses.
model = init_chat_model(
    "openai:gpt-4o-mini",
    temperature=0,
    max_tokens=256,
)

review = (
    "Pushpa Part 2 was a wild ride. Allu Arjun was on fire. "
    "Second half was a bit slow but the climax delivered."
)
print("[Part 1: invoke] classifying a review...")
verdict = model.invoke(
    f"Classify this Tollywood review as POSITIVE, NEGATIVE, or MIXED. "
    f"Reply with one word.\n\n{review}"
)
print(f"  -> {verdict.content}\n")


# --- Part 2: stream -------------------------------------------------------
# stream() yields AIMessageChunks. Print as they arrive so the user sees
# tokens in real time (chat-UI behaviour).
print("[Part 2: stream] streaming a pitch for RRR...")
print("  ", end="")
for chunk in model.stream("Write a 2-sentence pitch for the film RRR."):
    print(chunk.content, end="", flush=True)
print("\n")


# --- Part 3: batch + direct class import ----------------------------------
# Drop to the direct ChatOpenAI class so we can use frequency_penalty,
# which init_chat_model doesn't expose. Same .batch() API.
# batch() fires all 5 requests concurrently — ~5x faster than a loop.
print("[Part 3: batch] asking 5 films in parallel (direct ChatOpenAI)...")
direct = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    frequency_penalty=0.0,    # OpenAI-specific kwarg, not on the factory
)
prompts = [f"Is {m} rewatchable? Reply YES or NO." for m in MOVIES]
answers = direct.batch(prompts)
for movie, answer in zip(MOVIES, answers):
    print(f"  {movie:12s} -> {answer.content.strip()}")
print()


# --- Part 4: ainvoke (async) ----------------------------------------------
# astream / abatch / ainvoke all just `a`-prefix the sync names.
# Use these inside FastAPI handlers or any existing event loop.
print("[Part 4: ainvoke] async summary across rewatchability answers...")


async def summarise() -> str:
    summary_prompt = (
        "Tollywood rewatchability survey results:\n"
        + "\n".join(f"- {m}: {a.content.strip()}" for m, a in zip(MOVIES, answers))
        + "\n\nIn one sentence, which film stands out as the most rewatchable?"
    )
    r = await model.ainvoke(summary_prompt)
    return r.content


print(f"  -> {asyncio.run(summarise())}\n")


# --- Part 5: three input forms produce the same answer --------------------
# Every .invoke() input below is equivalent. Pick whichever style fits.
print("[Part 5: input forms] string / dict / class all give the same answer:")
q = "Name the director of Eega in two words."

r_str   = model.invoke(q)                                              # plain string
r_dict  = model.invoke([{"role": "user", "content": q}])               # dict form
r_class = model.invoke([HumanMessage(content=q)])                      # class form

for label, r in [("string", r_str), ("dict", r_dict), ("class", r_class)]:
    print(f"  {label:6s} -> {r.content}")

# Why this exercise covers the topic:
#   * init_chat_model used as the default factory (recommended path).
#   * Direct ChatOpenAI used once for a provider-specific kwarg.
#   * Common params (temperature, max_tokens, frequency_penalty) all
#     appear in real positions.
#   * All 4 invocation modes — invoke / stream / batch / ainvoke — show
#     up doing work, not just being mentioned.
#   * All 3 input forms — string, dict, class — are demonstrated to
#     produce equivalent results.
