"""Messages — Build a Tirupati trip-planning conversation.

This single exercise covers every subtopic from the Messages note:

  - All 4 message types  (System, Human, AI, Tool)
  - Class form AND dict form (both accepted, mixed freely)
  - Multi-turn conversation pattern (stateless model + growing list)
  - The tool-call dance  (.bind_tools + tool_call_id matching)
  - Multimodal HumanMessage (image as base64 data URL)
  - content_blocks (normalized view of the model's last reply)

THE TASK

Plan a Tirupati pilgrimage trip across 4 turns:

  Turn 1: System + Human, class form -> ask for arrival-day plan.
  Turn 2: Append AI reply, ask follow-up in dict form (mix the styles).
  Turn 3: Tool-call dance for temple darshan timings (manual loop,
          no create_agent).
  Turn 4: Multimodal — show an image and ask the model to describe it
          in one sentence.

At the end, inspect the final AIMessage's content_blocks.
"""

# ===== SOLUTION =====
import base64
import httpx
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool

load_dotenv()
model = init_chat_model("openai:gpt-4o-mini", temperature=0.3)


# --- The conversation tape (the entire state of the chat) -----------------
# Turn 1: System message sets persona + style. Human message is the user's
#         first question. Both as class instances (typed, easy to inspect).
messages = [
    SystemMessage(
        "You are a Tirupati pilgrimage planner. Keep replies to 2-3 short "
        "bullets. Mention pincodes when listing places."
    ),
    HumanMessage(
        "I land at Renigunta airport on Friday morning. Suggest a sensible "
        "plan for the rest of Day 1 before darshan."
    ),
]
turn1 = model.invoke(messages)
messages.append(turn1)              # <-- ALWAYS append the AI reply too
print("[Turn 1]"); print(turn1.content, "\n")


# --- Turn 2: same conversation, but the new user message is dict form -----
# Class form and dict form can be MIXED inside one messages list. The model
# doesn't care; it sees the OpenAI-style canonical messages either way.
messages.append({"role": "user",
                 "content": "Where should I have lunch near the airport, with pincode?"})
turn2 = model.invoke(messages)
messages.append(turn2)
print("[Turn 2]"); print(turn2.content, "\n")


# --- Turn 3: tool-call dance (manual loop, no create_agent) ---------------
# This is what create_agent does for you under the hood. Doing it by hand
# makes the message flow tangible.

@tool
def get_darshan_timings(date: str) -> str:
    """Get Tirumala temple darshan timings on a given date.

    Args:
        date: Date in YYYY-MM-DD format.
    """
    # Stub — real impl would call TTD.
    return (
        f"Darshan slots on {date}: Suprabhatam 3:00 AM, Sarva Darshan "
        "8:00 AM - 11:00 PM, free queue ~4 hours, ₹300 ticket ~1 hour."
    )


# bind_tools attaches the tool schemas so the model can decide to call them.
model_with_tools = model.bind_tools([get_darshan_timings])

messages.append(HumanMessage("What are the darshan timings on 2026-02-14?"))
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

# When the model wants to call a tool, .content is usually empty and the
# action lives in .tool_calls.
for tc in ai_msg.tool_calls:
    result = get_darshan_timings.invoke(tc["args"])
    # CRITICAL: tool_call_id must EXACTLY match tc["id"] or the next
    # invoke() will reject the sequence.
    messages.append(ToolMessage(
        content=result,
        tool_call_id=tc["id"],
        name=tc["name"],
    ))

# Second invoke — model now sees the ToolMessage and writes the final reply.
turn3 = model_with_tools.invoke(messages)
messages.append(turn3)
print("[Turn 3]"); print(turn3.content, "\n")


# --- Turn 4: multimodal HumanMessage --------------------------------------
# OpenAI's image endpoint can't fetch from every host (Wikimedia blocks it,
# for example). The robust pattern: download the image yourself and pass
# it as a base64 data URL.
img_url = "https://images.pexels.com/photos/2901215/pexels-photo-2901215.jpeg"
img_bytes = httpx.get(img_url, follow_redirects=True, timeout=20.0).content
img_b64 = base64.b64encode(img_bytes).decode()
data_url = f"data:image/jpeg;base64,{img_b64}"

messages.append(HumanMessage(content=[
    {"type": "text",      "text": "Describe what you see in this image in one short sentence."},
    {"type": "image_url", "image_url": {"url": data_url}},
]))
turn4 = model.invoke(messages)
messages.append(turn4)
print("[Turn 4]"); print(turn4.content, "\n")


# --- content_blocks: normalised view of the last reply --------------------
# .content is the raw payload (string or list of provider-specific dicts).
# .content_blocks is normalized — reasoning blocks from Anthropic and
# OpenAI both surface here as ReasoningContentBlock.
print("[content_blocks view of Turn 4]")
for block in turn4.content_blocks:
    print(f"  [{block['type']}] {block.get('text', block)}")

# Why this exercise covers the topic:
#   * All 4 message types appear in their natural positions (SystemMessage
#     once at top, HumanMessage at every user turn, AIMessage as every
#     reply, ToolMessage in the tool-call dance).
#   * Class form (turn 1) and dict form (turn 2) coexist in the same list.
#   * Multi-turn pattern: model is stateless; the messages list IS the
#     conversation state. We append the AI reply before the next turn.
#   * Manual tool-call dance shows what create_agent automates — model
#     returns tool_calls, you run the tool, append ToolMessage with the
#     matching tool_call_id, invoke again.
#   * Multimodal HumanMessage uses the base64 data URL pattern that works
#     against any image host.
#   * content_blocks gives the normalised reading view of the final reply.
