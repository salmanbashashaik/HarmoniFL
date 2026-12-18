# 9. Privacy: secure aggregation, differential privacy, ledger and audits

HarmoniFL layers four protections. None is enough on its own.

| Layer | Protects against | Code |
|---|---|---|
| Secure aggregation | The regional aggregator seeing one hospital's update | `secagg.py` |
| Patient-level DP-SGD | Anyone learning about one patient from updates or the released model | `dp.py`, `fl.local_train` |
| Federated analytics with noise | Small counts identifying patients before training | `analytics.py` |
| Ledger + audits | Unverifiable or buggy privacy claims | `ledger.py`, `audit/` |

## Secure aggregation (`secagg.py`)

Pairwise masking, a simplified version of Bonawitz et al. (CCS 2017):

1. Each hospital in a region makes an X25519 key pair and shares its public key.
2. Every pair of hospitals derives a shared secret (X25519 + HKDF) and expands it into a mask with a ChaCha20 stream.
3. Each hospital adds the masks it shares with higher-id hospitals and subtracts those it shares with lower-id ones. Values are fixed-point (24 fractional bits) modulo 2^64.
4. The aggregator adds the masked vectors. The masks cancel, and only the region's total remains.

Properties:

- **Exact:** the masked sum equals the plain sum to about 1e-7 (`test_secagg_sum_is_exact…`), and E5 equals E4 to 1.6e-8.
- **Masked vectors look random:** correlation between a masked vector and its input is about 0.
- **Thin groups:** `secure_sum` refuses groups smaller than `min_k` (`ThinGroupError`). With one hospital, the "sum" would be that hospital's update.
- **Limits:** honest-but-curious aggregator only, no dropout recovery (no Shamir secret sharing), and in this repo it runs in one process.

Secure aggregation is also used for the normalisation statistics, recalibration sums and the quality gate's network death-share reference. In the networked version ([docs/17](17-networked-federation.md)) the same protocol runs over HTTP with one-time keys per context; nodes refuse reused contexts and groups smaller than their policy allows.

## Patient-level differential privacy (`dp.py`, `fl.py`)

- **Mechanism:** DP-SGD with Opacus 1.6 inside each hospital. Each example's gradient is clipped to norm C = 1.0, and Gaussian noise is added.
- **Unit of privacy:** the patient. Because the cohort keeps only each patient's first ICU stay, one example = one patient, so per-example DP is per-patient DP.
- **Calibration:** the noise multiplier is chosen with Opacus' `get_noise_multiplier` so that the whole training run reaches the target ε at δ = 1e-5. The sample rate is q = 1/⌈n/B⌉ with batch size B = 32.
- **Accountant:** RDP. Our accounting matches Opacus' own accountant (ε = 2.9999 for a target of 3; `test_dp_hits_target_epsilon`).
- **Guarantee scope:** ε is per hospital. Validation patients are not covered (round selection and recalibration use them without noise; only a few scalars leave).

### Tuning without spending privacy

Trying several learning rates on private data multiplies the real privacy cost (three runs at ε = 3 can mean up to ε = 9). So DP arms tune their learning rate on a **synthetic proxy network** (same generator, different seed, no real patients) and then train once on the real hospitals. The reported ε covers that single private run. The cost was about 0.01 AUROC (0.698 vs 0.710).

## Federated analytics (`analytics.py`)

Feasibility counts get Laplace noise with scale 1/ε, and noisy counts below 11 are suppressed (the CMS small-cell rule). Every query is written to the ledger. Note: numpy's Laplace sampler is not hardened against floating-point attacks.

## Privacy ledger (`ledger.py`)

An append-only JSON-lines file. Every count query, non-DP statistic, model release and audit result gets an entry with ε, δ, accountant, unit of privacy, noise multiplier, sample rate, steps and the number of private runs. Each entry stores the SHA-256 hash of the previous one, so silent edits are detectable (`test_ledger_chain_detects_tampering`). The privacy statement is generated from the ledger, not written by hand. An example is in [results/demo_privacy_statement.md](results/demo_privacy_statement.md).

## Audits (`audit/`)

Audits are acceptance tests: they check that the protection actually works.

| Audit | What it asks | Result (synthetic demo) |
|---|---|---|
| One-run canary audit (Steinke, Nasr & Jagielski 2023), `onerun.py` | Does the model leak more than the claimed ε? 500 canaries in the largest hospital, half included at random, scored by logit, 100 guesses; gives a lower bound on ε | Noise off: ε ≥ 0.958 (the auditor has power). DP at ε = 1: ε ≥ 0.012, no violation |
| LiRA membership inference (Carlini et al. 2022), leave-one-out, `lira.py` | Can an attacker tell whether a patient was in training? | No DP: AUC 0.577, TPR 0.73% at 0.1% FPR. DP ε = 3: AUC 0.492, TPR 0.27% |
| Gradient-inversion probe, `inversion.py` | What can an aggregator reconstruct from what it sees? Cosine similarity of the reconstruction to the best-matching real record | One patient's gradient: 1.000 (exact). One hospital's update: 0.719. Regional secure sum: 0.504. One patient's gradient with DP: −0.421. Random baseline: 0.234 |

How to read these:

- A single patient's gradient gives away that patient's record exactly. That is why updates must never be seen individually.
- A regional sum is much less revealing, and DP noise destroys the reconstruction.
- The no-noise run is the auditor's self-test: if it had found nothing with noise off, the audit would be too weak to trust.
- The one-run audit uses input canaries and a pure-DP bound, so its lower bounds are loose. Use the authors' code or gradient canaries for publishable numbers.

## Hospital policies

Each hospital can state its own limits in a policy file: maximum training ε, whether DP is required, the smallest secure-aggregation group, a budget for count queries, the smallest releasable count. Refusals go into the ledger. See [docs/18](18-policy-and-query.md).

## Threat model and limits

- **In scope:** honest-but-curious regional aggregators and national coordinator; outside attackers querying the released model.
- **Out of scope:** malicious hospitals (poisoning), collusion beyond the thin-region case, side channels, network transport security.
- **Normalisation statistics** are protected by secure aggregation but are not DP; the ledger says so.
- **Cross-site patients:** a patient at k hospitals can lose up to k·ε. `crosssite-check` measures how common this is on real eICU.
