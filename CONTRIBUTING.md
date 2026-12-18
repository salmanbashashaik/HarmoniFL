# Contributing and team rules

## PhysioNet DUA rules (read before touching real data)

- **Never commit data.** Install the guard once per clone:

  ```bash
  ln -s ../../scripts/check_no_data.py .git/hooks/pre-commit
  ```

  It blocks `.csv`, `.csv.gz`, `.parquet`, `.duckdb`, `.ndjson` and similar files outside `harmonifl/mappings/`. `.gitignore` also excludes `data/` and `runs/`.
- **Every person who touches eICU or MIMIC rows needs their own PhysioNet credentialing.** Sharing data within a team or class is not permitted.
- **Never send credentialed rows, or outputs derived from them, to any online service or AI assistant.** That includes ChatGPT, Claude, Copilot Chat, Colab notebooks shared with outputs, and remote-desktop or "computer use" assistants that can read your screen or files. AI assistants may see code and synthetic data only. Local LLMs are fine.
- **Run credentialed steps yourself, in your own terminal,** with outputs outside the repo and outside cloud-synced folders.
- Clear notebook outputs before sharing. Only aggregate, non-identifying results (e.g. `shareable_summary.md`) go into reports or chats.

## Development

```bash
uv pip install -e ".[dev]"
pytest -q
```

- Keep the synthetic fixture as the default for tests and demos.
- Keep changes deterministic: seed with `zlib.crc32`, order SQL results explicitly, close DuckDB connections.
- Every privacy-relevant release must go through the ledger.

## Suggested ownership

- **Standards and data:** `adapters/`, `vocab.py`, `omop.py`, `dq.py`, `cohort.py`, Athena, Usagi, real eICU.
- **Privacy-ML:** `secagg.py`, `fl.py`, `dp.py`, `ledger.py`, `analytics.py`.
- **Evaluation and audit:** `audit/`, `metrics.py`, `experiments.py`, `figures.py`, seeds and statistics, the demo script.

With the four-layer direction in [docs/14](docs/14-meetings-and-next-steps.md), `policy.py` (Hrutil, Topic 2) and `query.py` (Krish, Topic 1) are the starting points for the teammates' work; the networked node (`node_service.py`) and coordinator are shared.

## Workflow

- Every change goes through a pull request that references an issue (`Closes #n`).
- CI runs the tests on every push; keep it green.
- Use the milestones to see what's next.

## Course GenAI policy

Disclose substantive AI help (see [AI_DISCLOSURE.md](AI_DISCLOSURE.md)). Be ready to explain every claim, design choice and line of code without AI in the individual oral defence. Quizzes and the defence are individual and AI-free.
