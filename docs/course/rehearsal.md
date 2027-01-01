# Synthetic rehearsal checklist

## Main study walkthrough

Use the [runbook](runbook.md#install) to prepare a local environment. Keep the training-order slides for the secondary study. For the primary question, practise the following 12-minute sequence. This is a suggested timing plan.

| Minutes | Demonstration | Acceptance check |
|---|---|---|
| 0–2 | Follow one first-day measurement through the [cohort definition](../08-cohort-and-features.md). | Name the prediction window and distinguish hospital mortality from ICU mortality. |
| 2–4 | Run the [count previews](runbook.md#plain-english-preview-and-local-approval) on synthetic inputs. | The age question produces a proposal. The return-within-30-days question needs clarification. Neither preview releases a count. |
| 4–7 | Open the [E13 paired table](../results/calibration_study_synthetic.md) and select ε = 3, all hospitals. | Find 0.065 before and 0.007 after fitting site intercepts. Explain why the share closed is about 89% and why AUROC stays fixed under that adjustment. |
| 7–9 | Open the [replication table](../results/calibration_size_and_clipping.md). | Explain how the gap could widen even when the private model's own loss decreased. |
| 9–11 | Show the [handoff](handoff.md) and contrast the three scores. | Identify the best ranking and the lowest Brier score. Explain why zero fits at C matter and why this offline run cannot measure DP. |
| 11–12 | Describe the evidence needed for a real-data extension. | State that synthetic results cannot validate clinical use. |

Use saved results for the longer experiments and label them as prior runs. Rehearse the live preview locally first. For Teams, test screen sharing at readable zoom and keep notifications and private windows hidden.

| Practice session | Date and presenters | Duration | Failed checks and owner | Retest |
|---|---|---|---|---|
| Classroom | Pending | — | — | — |
| Teams | Pending | — | — | — |

## Optional quality and decision-support walkthrough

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
