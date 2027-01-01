# Topic and ethics review request

Unsent draft for team review. It asks about the main question in [docs/21](../21-calibration-study.md). Send it only after all three of us agree on that question. Record any decision and its scope separately.

**To:** Professor Chen, copy to Bing Hu

**Subject:** CS 792 project: topic approval and a question about research ethics

Dear Professor Chen,

Thank you for approving our group in December. We would like your approval of our topic, and we have a question about research ethics.

**Topic.** Hospitals can train a prediction model together without sharing patient records. We want to test how patient-level differential privacy changes prediction quality at each hospital and whether a local adjustment helps. We look at two things: whether the predicted risks match what happens (calibration), and whether sicker patients get higher risks (ranking). The test case is death in hospital among intensive care patients.

**Data.** Our training and evaluation results use synthetic data. We have also tested data conversion on the public eICU demo. The next step would be the eICU Collaborative Research Database, a de-identified dataset from US hospitals. Salman has approved PhysioNet access and would run the analysis on his own computer. The rest of us would work with synthetic data and aggregate results only.

We have three questions:

1. Do you approve this topic for the course?
2. In our discussion on December 15 we wrote down "synthetic vs federated vs model". We took it to mean comparing three ways to build the model: from shared synthetic data, by federated training, and from pooled data. Is that what you had in mind?
3. Does an analysis of de-identified eICU data for a course project need research ethics review? If so, whom should we contact? Would the answer change if we publish the results later?

Would a synthetic study be acceptable for the course if data access or ethics review takes longer than the term?

Thank you,
Krish Patel, Salman Basha Shaik and Hrutil Patel

## Decision log

Professor Chen approved the group on 7 December 2026. The decisions below concern the study itself.

| Decision | Status | Evidence needed |
|---|---|---|
| The team's main question | Pending | Agreement of all three members, with the date |
| Topic and comparison | Pending | Instructor response and date |
| Analysis of eICU data | Pending | Whether ethics review applies, and the data access conditions |
| Publication | Pending | Confirmation of scope and any additional review |

Continue synthetic development while these questions are open. Keep any correspondence and access paperwork private. Record only a non-sensitive summary here. AI assisted in drafting and revising this request.
