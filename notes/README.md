# notes/

Topic-organized concept notes. **Each note is self-contained** — you can read it without the rest of the repo, and it can serve as a YouTube tutorial script on its own.

## Structure

```
notes/
  00_setup/        — env, install, verifying tracing
  01_langchain_basics/         — Models, Messages, Tools, Structured output, Streaming
  ...
```

Folder names are organizational (track the ROADMAP for progress); the file *content* never references phases — every note can stand alone.

## Note format (tutorial-ready)

Every topic note follows the same structure:

1. **In this note** — 3–5 bullets of what you'll be able to do after
2. **Why you need this** — the hook / motivation
3. **Mental model** — one paragraph or diagram that anchors everything
4. **Minimal complete example** — a fully runnable file (not a snippet)
5. **Going deeper** — variants and patterns
6. **Common pitfalls (FAQ)** — anticipated doubts
7. **Quick reference / cheat sheet** — compact table for review
8. **Resources** — official docs + cross-references + further reading

## Cross-references

Notes link by topic, not by phase. E.g. `See [Tools](03_tools.md)`, never "Phase 3".

## See also

- `../examples/<phase>/` — runnable Python per note
- `../exercises/<phase>/` — practice problems
- `../projects/` — end-to-end builds
- `../ROADMAP.md` — master tree + progress checkboxes
