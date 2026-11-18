# Agent Operating Rules

1. **Source of Truth:** Always read `ARCHITECTURE.md` and `TASKS.md` before writing or modifying code.
2. **Scope Discipline:** Only implement the single milestone requested in the user's prompt. Do not jump ahead to future milestones.
3. **Privacy & Zero-Cost Constraints:**
   - All user data, wardrobe images, feedback history, and SQLite databases (`data/wardrobe.db`) MUST remain 100% local.
   - Never send personal user details (height, weight, measurements, owned items) to external APIs. Only anonymized product text/specs may be sent to free-tier LLM APIs (Gemini Flash) when parsing messy retail descriptions.
4. **Soft Flagging Over Hard Bans:** Never silently delete or hide items based on fabric (e.g., fleece) or price. Attach contextual warning/info tags instead so the user can still buy loungewear or off-season steals.
5. **Self-Verification Required:** Before finishing any task, run tests or start the FastAPI server/CLI script to verify zero import, syntax, or runtime errors. Update `TASKS.md` by checking off `[x]` completed items.
