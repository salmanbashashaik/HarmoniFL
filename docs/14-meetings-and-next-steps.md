# 14. Meetings, team topics and next steps

## Team

- **Shaik Salman Basha**: HarmoniFL (this repo).
- **Krish** and **Hrutil**: the release side, i.e. what happens when data or results do have to leave a hospital.

The three candidate topics:

1. **Topic 1** (assumed Krish's): Can an AI-assisted tool help hospital data analysts choose a less detailed, policy-permitted output while preserving the answer to a researcher's stated question?
2. **Topic 2** (assumed Hrutil's): How can AI dynamically generalize healthcare data to maximize research utility while respecting individual patient consent, institutional privacy constraints and semantic correctness through formal verification?
3. **Topic 3** (Salman's): Can hospitals that can't share patient data train one model together that's nearly as good as pooling the data, with privacy each hospital can verify?

> The Krish/Hrutil assignment of Topics 1 and 2 is an assumption; swap if it's the other way round.

The common thread: getting research value out of hospital data without exposing patients. Topic 3 keeps data inside the hospital; Topics 1 and 2 control how detailed the data or results are when something does leave.

## Pitch used for the meeting with Helen (short version)

> So mine's called HarmoniFL. A lot of hospitals don't have enough patients to train a good model alone, and they can't pool their data because of privacy rules. So we move the model instead of the data. Each hospital trains on its own patients, and only masked updates leave.
>
> To make that work, each hospital converts its data to OMOP first and runs a quality check before joining. We add differential privacy and test it by attacking our own model. The test case is ICU mortality on eICU, and the final model shows up as a risk card in the EHR.
>
> It runs end to end on synthetic data right now. Training together gets close to pooling everything, and the next step is the real eICU data.
>
> Krish and Hrutil are looking at the other side: what happens when data does have to leave. Krish wants an AI assistant that helps analysts pick a less detailed output that still answers the researcher's question. Hrutil wants to make the data itself less detailed on the fly, in a way that respects consent and the hospital's rules, and is formally verified.
>
> Same goal underneath: research value without exposing patients. We'd love your take on which direction is strongest, or how to tie them together.

Likely questions and answers:

- **"How are Topics 1 and 2 different?"** Both make data less detailed under rules. Topic 1 is about one query's answer, with an analyst choosing; Topic 2 is about the dataset itself, with proofs. Topic 2 packs a lot into one question, so expect "which part comes first?"
- **"What's new in HarmoniFL?"** None of the pieces alone. The combination: catching bad data inside each hospital before secure aggregation hides it, and privacy a hospital can audit.
- **"How would they fit together?"** OMOP standard codes give Topic 2 ready-made code hierarchies to generalise along; the noisy counts HarmoniFL releases are exactly the kind of output Topic 1's tool would help choose.

## Notes from the discussion (Dec 15, 2026)

Transcribed from handwritten notes. The interpretation is ours and should be confirmed with Krish, Hrutil and Helen; the least certain items are marked.

| Note | Our reading |
|---|---|
| "Where to host the data — each node" | Each hospital is its own node and keeps its own data |
| "Express policy" → "layers of the arch" → "realistic scenario" | Each node states its own rules; these form layers of the architecture; the goal is a realistic scenario |
| "OMOP standards, elaborated" | Explain the OMOP part in more detail |
| "Synth vs federated vs model" *(uncertain)* | Compare sharing synthetic data, federated learning, and a centrally trained model. First version built as E12 ([docs/19](19-synthetic-vs-federated.md)) |
| "Federated query ⇒ … ; federated learning ⇒ how the model, how the weights … patients" *(partly uncertain)* | A federated query answers questions about patients across hospitals; federated learning trains model weights across hospitals |
| "Already novel ⇒ but demonstrate what it takes" | The idea doesn't need more novelty; show what it actually takes to make it work |

### What it suggests: one project, four layers

| Layer | What it does | Owner | Status |
|---|---|---|---|
| Data | Each hospital hosts its own OMOP database | Salman | Built |
| Policy | Each hospital writes its rules in a file: smallest count it will release, how detailed answers can be (age bands, code level), patient consent, privacy budget | Hrutil (consent, generalisation, verification) | v0 built ([docs/18](18-policy-and-query.md)); consent and code-level generalisation open (#16) |
| Query | A researcher asks a question; each hospital returns the least detailed answer its policy allows | Krish | v0 built: policy-aware stratified counts; the assistant that picks the least detailed answer is open (#15) |
| Learning | Federated training under the same policies | Salman | Built |

**Experiment:** answer the same question three ways (pooled synthetic data, federated learning, a central model as the upper bound) and measure accuracy, privacy cost, what each policy blocked, mapping effort, data moved and time taken. That measures "what it takes".

**Pushback on ourselves:** the weak spot for "realistic" was that HarmoniFL ran as one program on one machine. Since v0.7 each hospital runs as its own service with its own policy file and ledger, talking to a coordinator over HTTP ([docs/17](17-networked-federation.md)). It still runs on one machine with synthetic data; separate machines and real data are next.

## Next steps

All work is tracked as GitHub issues, grouped into milestones (v0.6 known gaps → v1.0 real eICU, plus Course W27).

### Done (v0.6–v0.8)

- Known gaps fixed: secure-aggregated gate reference, no small counts released, risk card waits for hour 24 and anchors on ICU admission, E8 over seeds with calibration-in-the-large (#1–#4).
- Hospitals as separate HTTP services with a networked coordinator, equal to the simulator (#5–#7).
- Policy files with enforcement and refusals in the ledger; policy-aware stratified counts (#12, #13, first version of #14).

### Next

1. Confirm the four-layer plan and owners with Krish and Hrutil (#27).
2. Validate on the open eICU demo, then the credentialed runs on your own machine (#22–#24).
3. Run nodes on separate machines (the containers run in CI, on one machine).
4. Load Athena vocabularies (#17), then Topics 1 and 2 on top of the query and policy layers (#15, #16).
5. Synthetic-data arm and the "what it takes" report (#18, #19).

## Course context

CS792/HLTH612, Winter 2027. The proposal draft and the term kit (week plan, assignment 1 kit, quiz coverage, demo script, documentation outline, oral-defence question bank) are in [course/](course/).
