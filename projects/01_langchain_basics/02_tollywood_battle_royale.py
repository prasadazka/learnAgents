"""Project 2 — Tollywood Box Office Battle Royale.

PROBLEM
-------
You're a Tollywood entertainment journalist for an AP-focused outlet.
Sankranti weekend always brings 3-4 simultaneous big-budget releases,
and your editor wants a "who wins the box office" prediction story to
go live BEFORE the films open. You have to:

  1. Pull data on each contender from a few fragmented sources
     (metadata API, past box-office records, song-buzz feed,
     audience-mention counter).
  2. Reason through it — bigger budget vs trending soundtrack vs lead
     actor's last 3 openings vs your readers' regional bias.
  3. Let your editor throw curveballs ("what if it rains?", "what if
     Allu Arjun's cameo gets confirmed?") and re-rank fast.
  4. Hand the CMS a STRICT JSON ranking — winner, runner-up, dark
     horse, ranked 4-film list, and the single biggest factor — so
     the production team can wire it straight into the headline card.

Two stubborn realities:
  * The song-buzz API rate-limits ~30% of calls. Your agent can't fail
    the whole analysis because Spotify timed out.
  * Your editor doesn't want a wall of JSON streamed at them while you
    chat. Keep the conversation human-readable; extract the JSON only
    at the very end.

SETUP
-----
  * 4 contenders for the 2026-01-14 Sankranti weekend:
    Pushpa 3: The Reign, Game Changer 2, Devara: Part 2, Kalki 2.
  * Reader bias: Hyderabad-based, prefers action genre.
  * Four stub tools: get_movie_metadata, get_box_office_history,
    get_user_genre_pref, check_song_buzz (this one flakes).

HINTS
-----
  * Before going deep, fan out a CHEAP broad-brush pass. model.batch
    over 4 one-line "audience vibe" prompts is perfect — one parallel
    LLM round-trip, no agent overhead.
  * For the deep analysis, force the agent to be systematic: in the
    SystemMessage, tell it to call metadata + history + buzz for EVERY
    film. Otherwise it'll skip the ones it "feels confident" about and
    your rankings will be lopsided.
  * Wrap check_song_buzz with retry middleware — after 3 attempts
    return a fallback ToolMessage so the agent reports "buzz unknown"
    rather than crashing mid-film.
  * The "what if rain hits" turn proves the multi-turn memory works.
    Use a stable thread_id and the agent will recompute against its
    earlier conclusions instead of restarting from scratch.
  * For the final JSON, run model.with_structured_output(BattleReport)
    over the conversation transcript. The schema enforces a ranked list
    of length 4, action genre Literals, and 0-1 win probabilities — the
    model can't smuggle in a 5th film or a half-ranked entry.

EXPECTED OUTPUT
---------------
  1. 🎬  4 parallel vibe lines (model.batch).
  2. Turn 1: full streamed analysis with 🔧 markers — get_movie_metadata
     ×4, get_box_office_history ×4, check_song_buzz ×4 — then a ranked
     verdict.
  3. Turn 2: re-ranking with the rain factor; ⚠️  retry warnings if
     the buzz feed flakes mid-recalc.
  4. Turn 3: a single-paragraph editorial verdict.
  5. 🏆  Final BattleReport JSON with winner, runner-up, ranked list,
     dark horse, key_factor.

Run:  python projects/01_langchain_basics/02_tollywood_battle_royale.py

(Phase 1 primitives touched: create_agent + checkpointer + @tool +
init_chat_model, multi-turn dict + class messages, 4 tool patterns +
@wrap_tool_call middleware, model.batch + model.with_structured_output,
and stream_events(v3) + interleave. Nothing from Phase 2+.)
"""

import asyncio
import random
from dataclasses import dataclass
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
random.seed(13)


# =========================================================================
# 1. The contenders — Sankranti 2026 Tollywood weekend
# =========================================================================
CONTENDERS = [
    "Pushpa 3: The Reign",
    "Game Changer 2",
    "Devara: Part 2",
    "Kalki 2: Yuga Sandhi",
]


# =========================================================================
# 2. Per-user context (typed, hidden from the model)
# =========================================================================
@dataclass
class UserContext:
    user_id:       str
    home_city:     str
    fav_genre:     Literal["action", "drama", "thriller", "biopic", "fantasy"]


# =========================================================================
# 3. Tools — 5 patterns
# =========================================================================

# --- Pattern A: simple @tool returning a string ---------------------------
@tool
def get_movie_metadata(title: str) -> str:
    """Get release date, director, lead actor, and budget for a Tollywood film."""
    catalog = {
        "Pushpa 3: The Reign":   "Dir: Sukumar · Lead: Allu Arjun · Budget: ₹450 cr",
        "Game Changer 2":        "Dir: S. Shankar · Lead: Ram Charan · Budget: ₹390 cr",
        "Devara: Part 2":        "Dir: Koratala Siva · Lead: NTR Jr · Budget: ₹320 cr",
        "Kalki 2: Yuga Sandhi":  "Dir: Nag Ashwin · Lead: Prabhas · Budget: ₹600 cr",
    }
    return catalog.get(title, f"No metadata for {title!r}.")


# --- Pattern B: Pydantic args_schema, dict return -------------------------
class HistoryQuery(BaseModel):
    actor:        str = Field(description="Lead actor's name, e.g. 'Allu Arjun'.")
    last_n_films: int = Field(default=3, description="How many recent films to consider.")


@tool(args_schema=HistoryQuery)
def get_box_office_history(actor: str, last_n_films: int = 3) -> dict:
    """Recent opening-weekend collections for a lead actor (in INR crore)."""
    table = {
        "Allu Arjun": [("Pushpa 2", 165), ("Pushpa", 65),  ("Ala Vaikunthapurramuloo", 50)],
        "Ram Charan": [("RRR",     130), ("Acharya", 32), ("Vinaya Vidheya Rama", 17)],
        "NTR Jr":     [("RRR",     130), ("Devara",  80), ("Janatha Garage", 38)],
        "Prabhas":    [("Kalki",   180), ("Salaar",  140),("Adipurush", 95)],
    }
    history = table.get(actor, [])[:last_n_films]
    avg = round(sum(c for _, c in history) / max(len(history), 1), 1)
    return {"actor": actor, "recent_openings": history, "avg_opening_cr": avg}


# --- Pattern C: ToolRuntime context + dict return ------------------------
@tool
def get_user_genre_pref(runtime: ToolRuntime) -> str:
    """Look up the current user's home city and favourite genre.
    Use this to gauge regional bias for predictions."""
    c = runtime.context
    return f"User {c.user_id}: home_city={c.home_city}, fav_genre={c.fav_genre}"


# --- Pattern D: sync @tool with simulated transient failures -------------
@tool
def check_song_buzz(title: str) -> str:
    """Check the social-media buzz score for a Tollywood film's soundtrack
    (TRENDING / RISING / NEUTRAL / FLAT).

    Args:
        title: Film title as released.
    """
    # ~30% chance of transient failure; the middleware retries.
    if random.random() < 0.3:
        raise ConnectionError("Saavn/Spotify API rate-limited")
    buzz = {
        "Pushpa 3: The Reign":   "TRENDING (Saami Saami remix is everywhere)",
        "Game Changer 2":        "RISING (Jaaragandi cover doing well)",
        "Devara: Part 2":        "NEUTRAL (only 1 single dropped so far)",
        "Kalki 2: Yuga Sandhi":  "TRENDING (Bhairava Anthem trending)",
    }
    return buzz.get(title, "FLAT (no buzz data)")


# =========================================================================
# 4. Middleware: retry transient errors
# =========================================================================
@wrap_tool_call
def retry_transient_errors(request, handler):
    """Retry up to 3 times on ConnectionError; otherwise return a polite
    ToolMessage so the agent keeps going gracefully."""
    last_err = None
    for attempt in range(1, 4):
        try:
            return handler(request)
        except ConnectionError as e:
            last_err = e
            print(f"\n  ⚠️  retry {attempt}/3: {e}")
    return ToolMessage(
        content=f"Buzz feed unavailable after 3 retries: {last_err}",
        tool_call_id=request.tool_call["id"],
    )


# =========================================================================
# 5. Build the analyst agent (Phase 1 surface only)
# =========================================================================
model = init_chat_model("openai:gpt-4o-mini", temperature=0)

agent = create_agent(
    model=model,
    tools=[
        get_movie_metadata,
        get_box_office_history,
        get_user_genre_pref,
        check_song_buzz,
    ],
    middleware=[retry_transient_errors],
    checkpointer=InMemorySaver(),
)

# Steering message; lives in state thanks to the checkpointer.
SYSTEM_PROMPT = SystemMessage(
    "You are a Tollywood box-office analyst. When asked to compare films, "
    "ALWAYS call get_user_genre_pref first, then for EACH film call "
    "get_movie_metadata, get_box_office_history (for that film's lead), "
    "and check_song_buzz. Reason out loud and give a clear ranked verdict."
)


# =========================================================================
# 6. Final structured-output schema
# =========================================================================
class MoviePrediction(BaseModel):
    title:             str
    lead_actor:        str
    genre:             Literal["action", "drama", "thriller", "biopic", "fantasy"]
    expected_opening_cr: float = Field(
        ge=0.0, le=500.0,
        description="Expected opening-weekend collection in INR crore.",
    )
    star_power_score:  int   = Field(ge=1, le=10)
    buzz_score:        int   = Field(ge=1, le=10)
    win_probability:   float = Field(ge=0.0, le=1.0,
                                     description="Probability this film tops the weekend.")


class BattleReport(BaseModel):
    weekend:        str = Field(description="Release weekend date, e.g. '2026-01-14'.")
    winner:         str = Field(description="Title predicted to top the box office.")
    runner_up:      str
    ranked:         list[MoviePrediction] = Field(
        description="All contenders, sorted by win_probability descending.",
        min_length=4, max_length=4,
    )
    dark_horse:     str = Field(description="The unexpected film that could upset.")
    key_factor:     str = Field(description="The single biggest factor swinging the result.")


# =========================================================================
# 7. Stream-one-turn helper (Phase 1 streaming primitives)
# =========================================================================
def stream_one_turn(query: str, config: dict, user: UserContext,
                    include_system: bool = False) -> None:
    """Send one user turn; print 🔧 lines as tools fire and tokens as they arrive."""
    print(f"\n┌── USER ──────────────────────────────────────────")
    print(f"│ {query}")
    print(f"└──────────────────────────────────────────────────")

    messages: list = []
    if include_system:
        messages.append(SYSTEM_PROMPT)
    messages.append({"role": "user", "content": query})

    stream = agent.stream_events(
        {"messages": messages},
        config=config,
        context=user,
        version="v3",
    )

    print("ANALYST: ", end="", flush=True)
    seen_tools: set = set()
    for name, item in stream.interleave("messages", "tool_calls"):
        if name == "tool_calls":
            tc_id = getattr(item, "tool_call_id", None) or id(item)
            if tc_id not in seen_tools:
                seen_tools.add(tc_id)
                print(f"\n  🔧 {item.tool_name}(...)", end="", flush=True)
        elif name == "messages":
            for delta in item.text:
                print(delta, end="", flush=True)
    print()


# =========================================================================
# 8. Batch demo — model.batch produces parallel "audience vibe" lines
#    for every contender. Pure Phase 1 model batching.
# =========================================================================
def audience_vibes() -> dict[str, str]:
    print("\n┌── AUDIENCE VIBES ────────────────────────────────")
    print("│ model.batch — 4 parallel one-liners")
    print("└──────────────────────────────────────────────────")
    prompts = [
        f"In ONE sentence, describe the typical Tollywood fan reaction "
        f"to a film like '{title}'. No quotes, just the sentence."
        for title in CONTENDERS
    ]
    answers = model.batch(prompts)
    vibes = {}
    for title, ans in zip(CONTENDERS, answers):
        line = ans.content.strip()
        vibes[title] = line
        print(f"  🎬 {title:25s} → {line}")
    return vibes


# =========================================================================
# 9. Async-tool bonus (covers the async-@tool subtopic)
# =========================================================================
@tool
async def fetch_social_mentions(title: str) -> str:
    """Async — fetch 24-hour social-media mention count for a film."""
    await asyncio.sleep(0.05)
    counts = {
        "Pushpa 3: The Reign":   "412k mentions (#Pushpa3 trending #1)",
        "Game Changer 2":        "180k mentions",
        "Devara: Part 2":        "95k mentions",
        "Kalki 2: Yuga Sandhi":  "380k mentions",
    }
    return counts.get(title, "no data")


async def async_tool_side_demo() -> None:
    print("\n┌── BONUS ─────────────────────────────────────────")
    print("│ Async @tool side demo: fetch_social_mentions")
    print("└──────────────────────────────────────────────────")
    bonus = create_agent(model=model, tools=[fetch_social_mentions])
    result = await bonus.ainvoke({
        "messages": [{"role": "user",
                      "content": (
                          "Call fetch_social_mentions for these exact titles and "
                          "report the counts: 'Pushpa 3: The Reign', "
                          "'Kalki 2: Yuga Sandhi'."
                      )}]
    })
    print(result["messages"][-1].content)


# =========================================================================
# 10. Main
# =========================================================================
def main() -> None:
    user = UserContext(
        user_id="u_77",
        home_city="Hyderabad",
        fav_genre="action",
    )
    config = {"configurable": {"thread_id": "battle-sankranti-2026"}}

    # --- Pre-flight: parallel one-line vibes ----------------------------
    audience_vibes()

    # --- Turn 1: kick off the showdown (carries the SystemMessage) -----
    stream_one_turn(
        f"Sankranti 2026 weekend — these 4 films release the same Friday: "
        f"{', '.join(CONTENDERS)}. Analyse each, then declare a winner and a "
        "dark-horse. Be concise.",
        config, user,
        include_system=True,
    )

    # --- Turn 2: scenario tweak (proves the memory works) --------------
    stream_one_turn(
        "Now assume the Hyderabad rains hit on Friday and Saturday — that "
        "hurts walk-ins by ~25%. Does the ranking change?",
        config, user,
    )

    # --- Turn 3: ask for one final concise summary (used for extraction)
    print("\n┌── USER ──────────────────────────────────────────")
    print("│ Give me the final verdict in one paragraph.")
    print("└──────────────────────────────────────────────────")
    final = agent.invoke(
        {"messages": [{"role": "user",
                       "content": "Give me the final verdict in one paragraph."}]},
        config=config,
        context=user,
    )
    print("ANALYST:", final["messages"][-1].content)

    # --- Structured extraction over the full transcript ----------------
    print("\n┌── STRUCTURED EXTRACTION ─────────────────────────")
    print("│ model.with_structured_output(BattleReport)")
    print("└──────────────────────────────────────────────────")

    transcript = "\n".join(
        f"{m.type.upper()}: {m.content}"
        for m in final["messages"]
        if getattr(m, "content", None)
    )
    extractor = model.with_structured_output(BattleReport)
    report: BattleReport = extractor.invoke(
        "Extract a strict BattleReport from this Tollywood weekend analysis. "
        "The 'ranked' list MUST contain all 4 films, sorted by win_probability "
        "descending.\n\n" + transcript
    )

    print("\n🏆 BATTLE REPORT (structured)\n")
    print(report.model_dump_json(indent=2))

    # --- Bonus: async-tool pattern ------------------------------------
    asyncio.run(async_tool_side_demo())


main()
