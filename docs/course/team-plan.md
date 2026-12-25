# Decisions for the next team meeting

This is a proposed interpretation of the [December 15 notes](../14-meetings-and-next-steps.md). Each owner should accept or amend the work before we use these roles in the proposal.

| Layer | Proposed lead | What the next person needs | Acceptance check |
|---|---|---|---|
| Local data | Salman | Versioned OMOP schema, units and cohort window | Compare the same synthetic admission through both adapters |
| Policy | Hrutil | Machine-readable permissions, consent scope and refusal reasons | A change in consent blocks a prohibited release |
| Query | Krish | Cohort count definition, chosen detail and privacy cost | A vague request triggers clarification before the count budget changes |
| Learning | Salman | Allowed participating sites, weights and evaluation summary | A held-out site contributes no fitting or normalization data |

## Decision to record

Does “synth vs federated vs model” mean pooling locally generated synthetic rows, exchanging model updates, and training centrally on pooled source data as a simulation reference? An alternative third arm is a frozen model transferred without local fitting. These answer different questions. Confirm the comparator with the instructor before freezing the study.

Use the same feature window, patient split and target across methods. Keep sequential forward and reverse transfer as paired tests of order effects. Record which sites each method may use, and report the loss of coverage if participation differs.

- [ ] Krish confirms query scope and evaluation responsibilities.
- [ ] Hrutil confirms the policy and verification boundary.
- [ ] Salman confirms ownership of data and learning.
- [ ] Record the instructor's interpretation, date and resulting changes here.

AI-assisted planning draft. No assignments or approvals have been recorded.
