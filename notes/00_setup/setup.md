# Phase 0 — Setup

## What you've got

- `.venv/` — isolated Python 3.13 virtual environment created with **uv**
- `requirements.txt` — pinned LangChain stack (langchain 1.3, langgraph 1.2, langsmith 0.8)
- `.env.example` — template; copy to `.env` and fill in keys
- `examples/00_setup/hello_trace.py` — verification script

## Key fact about uv on this machine

Your network blocks uv's bundled cert chain. **Always pass `--native-tls`** to uv pip commands:

```powershell
uv pip install --native-tls -r requirements.txt
uv pip install --native-tls <new-package>
```

## Activating the venv (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

After activating, `python`, `pip`, etc. all resolve to the venv. To leave: `deactivate`.

Alternatively, skip activation and run scripts directly via:
```powershell
uv run python examples/00_setup/hello_trace.py
```

## Fill in `.env`

Copy `.env.example` → `.env`, then fill in:

- `LANGSMITH_API_KEY` — from https://smith.langchain.com → Settings → API keys (free tier is fine)
- `LANGSMITH_PROJECT` — leave as `learnAgents` (will be created on first trace)
- At least one of `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`

## Verify

```powershell
python examples/00_setup/hello_trace.py
```

Expected output: `Response: 'pong'` and instructions to check the trace in LangSmith UI.

If you see the trace at https://smith.langchain.com under project `learnAgents` — Phase 0 is done.

## Gotchas

- LangChain 1.x renamed `langchain.agents.create_agent` (it's in the top-level `langchain` package now). Older tutorials using `langchain.agents.AgentExecutor` are pre-1.x style — ignore those.
- `LANGSMITH_TRACING=true` is the v0.4+ flag (older docs use `LANGCHAIN_TRACING_V2`).
- On Windows + uv: TLS issue is corporate-network related, not a bug. `--native-tls` solves it permanently.
