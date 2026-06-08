"""Phase 0 — Verify env is wired and LangSmith tracing works.

Run:  uv run --native-tls python examples/00_setup/hello_trace.py
   or after activating .venv:  python examples/00_setup/hello_trace.py

What this proves:
  - .env keys load
  - At least one model provider responds
  - The call appears as a trace in your LangSmith project
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def env_status() -> dict[str, bool]:
    keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"]
    return {k: bool(os.getenv(k)) for k in keys}


def pick_model():
    """Return (provider_name, langchain_chat_model) for whichever key is set."""
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return "openai", ChatOpenAI(model="gpt-4o-mini", temperature=0)
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return "anthropic", ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)
    return None, None


def main() -> int:
    status = env_status()
    print("Env status:")
    for k, ok in status.items():
        print(f"  {'OK ' if ok else 'MISSING'}  {k}")

    if not status["LANGSMITH_API_KEY"]:
        print("\nLANGSMITH_API_KEY missing — fill .env first (copy from .env.example).")
        return 1
    if not (status["OPENAI_API_KEY"] or status["ANTHROPIC_API_KEY"]):
        print("\nNo model provider key. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env.")
        return 1

    # LangSmith tracing is on by default when LANGSMITH_API_KEY is set in 0.4+.
    # Explicit flag for clarity:
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    project = os.getenv("LANGSMITH_PROJECT", "learnAgents")
    os.environ["LANGSMITH_PROJECT"] = project

    provider, model = pick_model()
    print(f"\nProvider: {provider} — sending 1 message...")

    response = model.invoke("Reply with exactly: pong")
    print(f"Response: {response.content!r}")
    print(f"\nLangSmith project: {project}")
    print("Open https://smith.langchain.com and look for the trace under that project.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
