# HarmoniFL course materials

CS 792 / HLTH 612, University of Waterloo, Winter 2027

| Assessment | Materials | Before submission |
| --- | --- | --- |
| Individual literature review, 15% | [Krish's critique and references](Krish_Patel_Literature_Review.pdf) and [recording slides](Krish_Patel_Recording_Slides.pdf) | Krish should check the papers, revise the interpretation independently and record the talk. Other students prepare their own reviews. |
| Group proposal, 15% | [Research proposal](HarmoniFL_Proposal.pdf) | Confirm roles and the six hypotheses together. Check the current LEARN template and instructor feedback. |
| Presentation and demo, 20% | [Editable PowerPoint with notes](HarmoniFL_Presentation.pptx) and [demo program](demo_e13.py) | Rehearse and deliver both classroom and Teams sessions. |
| Technical documentation, 10% | [Report and operating instructions](HarmoniFL_Report.pdf) | Check the acceptance tests in Appendix A against the version demonstrated. |

[Source and build instructions](latex/README.md) cover macOS, Windows and Overleaf. Edit the PowerPoint directly. Its chart has an embedded data sheet. Keep the separate [training order presentation](HarmoniFL.pdf) for background questions.

## Team demonstration

Use the 12-minute plan as a rehearsal target. Check the final time limit on LEARN. Present the title slide in full screen with notes on the presenter's display. Share just the slides and terminal during Teams. Use synthetic inputs only.

### Before presenting

From the repository root, follow [installation](runbook.md#install). Use a new output directory. If runs/review already exists, choose a new name throughout. Prepare the small network once.

```text
harmonifl build-synthetic --small --out runs/review
harmonifl policy init --network runs/review/network
```

### Live cues

**0–2 minutes, slides 1–3.** Ask the audience to pool the two 100-patient groups. Explain why their errors cancel. Trace an ICU measurement to the common feature set. A missing mapping can look like an absent test.

**2–3.5 minutes, slide 4.** Ask which of these requests the system can interpret. Run each line separately.

```text
harmonifl preview "count patients by age group" --network runs/review/network
harmonifl preview "how many patients returned within 30 days" --network runs/review/network
```

Point out the age grouping and the clarification decision. No count should appear. A preview spends no release budget. If a command fails, switch to the [documented examples](../count-preview.md) and explain that these are expected behaviours.

**3.5–5 minutes, slide 5.** Show saved results for the [quality gate](../07-data-quality-gate.md), [privacy audits and ledger](../09-privacy.md) and [risk card](../11-cds-hooks.md). Ask why an audit can expose a broken claim but cannot prove a correct one.

**5–7.5 minutes, slides 6–8.** Show how to calculate the fraction of the gap closed. These commands use only Python 3 and the [archived paired estimates](../results/calibration_study_synthetic.md). They perform arithmetic live on prior experiments. Use python3 on macOS or py -3 on Windows if necessary.

```text
python docs/course/demo_e13.py --epsilon 3
python docs/course/demo_e13.py --epsilon 1
```

At epsilon 3, expect 0.065 before and 0.007 after the adjustment. This gives 89.2% from rounded gaps. At epsilon 1, the AUROC change is −0.014. Ask whether adding the same number to every logit can reverse the ranking.

**7.5–9.25 minutes, slides 9–10.** Open the [replication results](../results/calibration_size_and_clipping.md). Ask how the gap can widen when the private model itself improves. The reference improved more. Compare the starting gaps before discussing the percentage closed. Then show how the private learning rate changed the result at fixed hospitals.

**9.25–10.75 minutes, slide 11.** Show the [transfer receipt](handoff.md) from the separate laptop test. Ask which checkpoint to choose for ranking and which for squared probability error. Hospital C only evaluated. Manual transfer did not provide differential privacy.

**10.75–12 minutes, slide 12.** Explain the limits of the training budget and the unresolved [site enforcement issue](https://github.com/salmanbashashaik/HarmoniFL/issues/91). Keep real-data validation conditional on approvals. Record actual times and any failed checks in the [rehearsal log](rehearsal.md).

### Optional full experiment outside the talk

With HarmoniFL installed, run `python docs/course/demo_e13.py --rerun` from the repository root. It creates a fresh runs/e13-course directory and refuses to reuse one. It requests the 40-site, five-seed synthetic configuration from the report, including network seed 42 and clip norm 1. This can take substantial CPU time. The default CLI configuration has different site counts. Keep generated outputs local.

## Individual recording plan

Use the [PDF slides](Krish_Patel_Recording_Slides.pdf) in full-screen mode. Follow the length and format posted on LEARN. Explain the argument in your own words.

1. Start with one patient and three ICU stays. Ask which unit a hospital would count.
2. Compare the two eICU totals and explain why their ratio cannot estimate readmission probability.
3. Show Table 3 from [Newton et al.](https://doi.org/10.1136/amiajnl-2012-000896). Identify the PPV denominator and the missing site-level sample sizes.
4. Work through the two fictional hospitals. Distinguish selecting reliable cases for research from estimating the number of people with a condition.
5. Explain how a data cutoff affects a return count. Propose one check on fictional records and one local validation using unflagged records.
6. Credit the sources and acknowledge AI assistance. Check that the final audio is clear and that the slide text is readable.

OpenAI Codex helped prepare the papers, slides, speaker notes and demonstration script. Claude reviewed and revised the proposal, report and group slides, drawing on a critique from Google Gemini. The team remains responsible for review and verification. See [project disclosure](../../AI_DISCLOSURE.md).
