# Synthetic rehearsal checklist

Prepare a fresh synthetic run before the session. Use an isolated local environment and keep generated outputs out of git.

```bash
harmonifl demo --out runs/rehearsal
python -m pytest -q tests/test_cds.py
```

| Time | Action | What to verify |
|---|---|---|
| 0–2 min | Explain the first-day ICU window and the held-out evaluation question | State which data may leave each simulated site |
| 2–5 min | Compare the clean and injected-fault arms in the E8 output | Identify one broken unit, the failed check and the effect of exclusion on AUROC |
| 5–8 min | Show the existing synthetic audit result and corresponding ledger event | Explain why a test of one release cannot establish privacy for the full pipeline |
| 8–10 min | Run the integrity check below and inspect the generated privacy statement | The ledger verifies and the audit entry matches the statement |
| 10–12 min | Launch the local service and send a synthetic CDS request | Confirm patient, time window and provenance, or explain a withheld score |

```bash
python -c "from harmonifl.ledger import Ledger; l=Ledger('runs/rehearsal/ledger.jsonl'); assert l.verify() and any(e['kind']=='audit' for e in l.entries())"
harmonifl serve --model runs/rehearsal/models/E7_eps3.npz
```

From a second terminal, run `python scripts/cds_demo_request.py`. Keep the service local. Use a synthetic sandbox only. If the service fails, show a saved synthetic response and identify it as a replay. Never edit the original ledger.

Record presenter, date, actual duration, missed checks and follow-up owner after a timed run. The team still needs to rehearse the live and Teams versions. AI-assisted preparation guide.
