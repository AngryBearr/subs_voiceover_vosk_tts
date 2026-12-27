# AGENTS.md

English video → ASR, speakers & timed translation (`stt/`) → Russian TTS (`voiceover/`) → mix (`stt/mix.py`).

## Commands (from repo root)

- Run modules: `subs_env/bin/python -m <module> ...` (no venv activation needed).
- Verification check: `subs_env/bin/python -m pytest tests -q`.
- Env self-test / setup: `subs_env/bin/python -m stt.selftest` · `bash scripts/setup_envs.sh [target]`.
- Link shared folder in a worktree: `bash scripts/link_shared.sh`.
- Add Python deps to `subs_env`: `VIRTUAL_ENV=$PWD/subs_env uv pip install --override overrides-onnxruntime.txt <pkg>`,
  then pin the exact version in `requirements.txt`.

## Non-Obvious Project Rules

- **Shared folder (`~/subs_voiceover_shared`):** virtualenvs (`*_env`), `models/`, `output/`, `.env`, `*.local.json`
  and optional local agent memory (`AGENTS.local.md`, `CLAUDE.local.md`) live once there and are symlinked via
  `scripts/link_shared.sh`. Never copy them into a worktree or create local venvs.
- **ONNX Runtime:** `subs_env` must keep `onnxruntime-gpu` via `overrides-onnxruntime.txt`; never let installs replace
  it with CPU `onnxruntime`.
- **GPU experiments:** debug and compare on short, speech-dense clips; save full-episode runs for final verification.
- **Experiment records outlive audio:** before deleting temporary experiment audio, record metrics and conclusions in
  `docs/experiments.md` or `docs/history.md`, and consult those reports even when audio files are gone.
- **Compatibility & secrets:** keep new CLI flags optional with safe defaults, preserve subtitle JSON (UTF-8,
  `ensure_ascii=False`, `text: list[str]`), and never print or commit `.env` or OpenCode `auth.json`.
- **Language:** write code, comments, and technical docs in English (except Russian user guides docs/readme.md, docs/*.ru.md).

## Docs (read on demand)

- `README.md` — overview, environments, quick start, repository layout.
- `docs/stt_local.md` · `docs/configuration.md` — pipeline internals, config layers, presets.
- `docs/experiments.md` — what was already tried and rejected (check before proposing changes).
- `docs/roadmap.md` · `docs/history.md` — open items and completed milestones.
- If a gitignored `AGENTS.local.md` (Claude Code: `CLAUDE.local.md`) exists in the repo root and is not already loaded
  by your harness, read it for machine-local user preferences and operational rules.
