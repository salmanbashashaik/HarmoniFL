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
- **Exact in random rounds:** in 48 random rounds (every group size from 1 to 24 twice, a random `min_k`, vectors of 1 to 3,000 values, each hospital's values uniform on ±s for its own s between 1e-6 and 1e9, and random dropouts up to n − t) the result is bit for bit the survivors' unmasked fixed-point sum, which is the plain sum to within 2^-25 per value (`test_secagg_random_rounds_equal_the_plain_sum`).
- **Masked vectors look random:** correlation between a masked vector and its input is about 0. In 24 random rounds of the same kind (every group size once, vectors of at least 500 values), no coordinate of a masked vector equals its unmasked value, and the correlation stays below 6/√length (`test_secagg_random_masked_vectors_hide_their_inputs`). The masks come from fresh random keys on every run, so the correlation check has about a 2e-9 chance per vector of failing by chance.
- **Thin groups:** `secure_sum` refuses groups smaller than `min_k` (`ThinGroupError`). With one hospital, the "sum" would be that hospital's update.
- **Limits:** honest-but-curious aggregator only.

### Dropped hospitals (double masking)

Without recovery, a hospital that vanishes after the key round leaves its pairwise masks in the other hospitals' vectors, and the round stalls. `secure_sum` uses Bonawitz et al.'s double masking:

1. In the key round each hospital also draws a random self-mask seed, and splits its X25519 private key and its seed into t-of-n Shamir shares (over the prime 2^521 − 1), one share per group member. The threshold t is a majority of the group and never below `min_k`.
2. Each hospital adds a self-mask (a ChaCha20 stream from its seed) on top of its pairwise masks.
3. If up to n − t hospitals drop before sending their masked vector, each survivor reveals its share of every survivor's seed and of every dropped hospital's key, never both for one hospital.
4. The aggregator rebuilds those seeds and keys, subtracts the survivors' self-masks and cancels the masks survivors shared with the dropped hospitals. What remains is the exact sum over the survivors.

- **Exact after dropouts:** one and two dropouts out of five give the survivors' sum (`test_secagg_recovers_exact_sum_after_dropouts`). With no dropouts the result is bit-for-bit the old one, so E4–E5 and the networked comparison are unchanged.
- **A late vector stays hidden:** if a "dropped" hospital's vector turns up after all, the aggregator knows that hospital's key and can strip its pairwise masks, but the self-mask still hides the input, and no survivor will now reveal a share of its seed (`test_secagg_late_vector_of_dropped_hospital_stays_hidden`). Because t is a majority, even an aggregator that told hospitals different stories about who dropped couldn't collect t shares of both secrets of one hospital (that takes 2t > n hospitals).
- **Too few survivors:** fewer than t (or `min_k`) survivors and the round is refused, by the aggregator and by each hospital asked for shares (`test_secagg_refuses_when_fewer_than_threshold_survive`).
- **Over HTTP too:** in process the shares are handed straight to each member; between hospital nodes they travel through the coordinator encrypted to their holder (ChaCha20-Poly1305), under a second X25519 key pair per node. The coordinator rebuilds a dropped node's mask key, so that key must not also open the shares the node sent, or the coordinator could rebuild its seed as well. Each node checks that t is a majority, and it reveals shares only if the survivors meet its policy's `min_secagg_k`. A node shut down mid-round leaves the exact sum of the others (`test_secure_sum_over_http_survives_a_node_killed_mid_round`; protocol in [docs/17](17-networked-federation.md#secure-aggregation-over-http)). The study then carries on without that node, as long as every later sum still meets its threshold and every hospital's minimum group (`test_networked_study_carries_on_without_a_node_that_stops_answering`).

Secure aggregation is also used for the normalisation statistics, recalibration sums and the quality gate's network death-share reference. In the networked version ([docs/17](17-networked-federation.md)) the same double-masking protocol runs over HTTP with one-time keys per context; nodes refuse reused contexts, thresholds that aren't a majority, and groups or sets of survivors smaller than their policy allows.

## Patient-level differential privacy (`dp.py`, `fl.py`)

- **Mechanism:** DP-SGD with Opacus 1.6 inside each hospital. Each example's gradient is clipped to norm C = 1.0, and Gaussian noise is added.
- **Unit of privacy:** the patient. Because the cohort keeps only each patient's first ICU stay, one example = one patient, so per-example DP is per-patient DP.
- **Calibration:** the noise multiplier is chosen with Opacus' `get_noise_multiplier` so that the whole training run reaches the target ε at δ = 1e-5. The sample rate is q = 1/⌈n/B⌉ with batch size B = 32.
- **Accountant:** RDP. Our accounting matches Opacus' own accountant (ε = 2.9999 for a target of 3; `test_dp_hits_target_epsilon`).
- **Randomness:** DP assumes nobody can predict the noise. Opacus draws the Poisson sampling and the noise from torch's generator, a Mersenne Twister, which isn't a cryptographic generator: 624 consecutive outputs give away its state, and a seed keeps only 32 bits. On a hospital node neither comes from it. For every training request the node draws both from the operating system's cryptographic generator (`secrets`), never from the run's seed, which the coordinator chooses and could regenerate them from. Opacus' `secure_mode` would do this but needs `torchcsprng`, which isn't installed, so `dp.py` keeps Opacus' clipping, scaling and accounting and replaces only the two draws:
  - *Sampling* (`dp.OSPoissonLoader`): as many batches per epoch as Opacus' loader gives, and each patient joins each batch independently when a 64-bit draw falls below ⌊q·2^64⌋, so with probability at most q, the rate the accountant uses, and less by under 2^-64 (`test_os_poisson_loader_keeps_opacus_batches_and_never_exceeds_its_rate`).
  - *Noise* (`dp.os_gaussian`, `dp.OSNoiseDPOptimizer`): each value is the sum of four Box–Muller samples from 53-bit uniforms, halved, which is how `secure_mode` hardens Gaussian noise against floating-point attacks (Holohan and Braghin 2021; `test_os_gaussian_is_normal_and_comes_only_from_the_os`). With every patient in one batch, the update spreads by lr·σ·C/n, as with Opacus' own noise (`test_node_dp_noise_has_the_size_of_opacus_noise`).

  With the operating system's stream held fixed, the same training request gives the same update however torch's generator was set, and torch's samplers are never called, so nothing else feeds the node's randomness (`test_node_dp_randomness_comes_only_from_the_os`). Left free, the same request twice gives different updates, whether only the sampling, only the noise or both are random (`test_node_draws_dp_sampling_and_noise_from_fresh_randomness`). The simulator seeds torch with the run's seed, so its numbers are reproducible.
- **Guarantee scope:** ε is per hospital. Validation patients are not covered (round selection and recalibration use them without noise; only a few scalars leave).

### Tuning without spending privacy

Trying several learning rates on private data multiplies the real privacy cost (three runs at ε = 3 can mean up to ε = 9). So DP arms tune their learning rate on a **synthetic proxy network** (same generator, different seed, no real patients) and then train once on the real hospitals. The reported ε covers that single private run. The cost was about 0.01 AUROC (0.698 vs 0.710).

## Federated analytics (`analytics.py`)

Feasibility counts get discrete Laplace noise: an integer y with probability proportional to exp(−ε|y|), the whole-number form of Laplace noise with scale 1/ε, which makes a count of sensitivity 1 ε-DP. Noisy counts below 11 are suppressed (the CMS small-cell rule). Every query is written to the ledger. The sampler is exact (Canonne, Kamath & Steinke 2020, Algorithm 2): it works in integers on the exact rational value of ε, so the floating-point attacks on textbook Laplace samplers (Mironov 2012) don't apply, and it takes its random integers from `secrets.SystemRandom`, the operating system's cryptographic generator (`test_discrete_laplace_draws_exactly_its_distribution`, `test_every_count_release_adds_discrete_laplace_noise…`). Each hospital draws the noise for every answer afresh, here and in the query layer, and a node's `/count` ignores any seed in the request: noise from a seed anyone could know could be subtracted (`test_query_noise_is_fresh…`, `test_feasibility_noise_is_fresh…`, `test_node_count_draws_fresh_noise…`).

## Privacy ledger (`ledger.py`)

An append-only JSON-lines file. Every count query, non-DP statistic, model release and audit result gets an entry with ε, δ, accountant, unit of privacy, noise multiplier, sample rate, steps and the number of private runs. Each entry stores the SHA-256 hash of the previous one, so an entry edited with its hash left as it was is detected (`test_ledger_chain_detects_tampering`). The hashes have no key, so whoever writes the ledger can also rewrite it and hash it again, or drop its last entries, and it still verifies ([docs/22](22-how-it-works.md#8-ledger-a-record-of-every-release-and-the-statement-made-from-it), [known gaps](13-known-gaps.md#privacy-doc)). The privacy statement is generated from the ledger, not written by hand. An example is in [results/demo_privacy_statement.md](results/demo_privacy_statement.md).

## Audits (`audit/`)

Audits are acceptance tests: they check that the protection actually works.

| Audit | What it asks | Result (synthetic demo) |
|---|---|---|
| One-run canary audit (Steinke, Nasr & Jagielski 2023), `onerun.py` | Does the model leak more than the claimed ε? 250 canaries in the largest hospital (±1 in every feature, about a patient's scale, all labelled death), half included at random, scored by logit, 100 guesses; gives a lower bound on ε for (ε, δ)-DP | Noise off: ε ≥ 1.63 (the auditor has power; 1.19 to 2.04 over 5 draws of the canaries). DP at ε = 1: ε ≥ 0 in all 5, no violation |
| White-box one-run audit (the paper's Dirac gradient canaries), `onerun.run_white_box` | Does a hospital node's DP-SGD add the noise its accountant assumes? 5,000 gradient canaries in the largest hospital, half in the run, each in its own input column that every patient has at 0; at each step a canary in the run joins with the accountant's sampling rate and adds the clipping norm to its coordinate, under the node's own noise; scored by how far its coordinate moved, 500 guesses; trained as a node trains (sampling and noise from the operating system) | Test network, logistic regression, 60 epochs: ε = 1: ε ≥ 0.29, no violation (input canaries: 0). ε = 3: ε ≥ 1.10. Noise off: all 500 guesses right, ε ≥ 4.98. A node adding a quarter of the noise it claims at ε = 1 is caught (`test_white_box_audit_catches…`). Not yet in `harmonifl suite` |
| LiRA membership inference (Carlini et al. 2022), leave-one-out, `lira.py` | Can an attacker tell whether a patient was in training? | No DP: AUC 0.577, TPR 0.73% at 0.1% FPR. DP ε = 3: AUC 0.492, TPR 0.27% |
| Gradient-inversion probe, `inversion.py` | What can an aggregator reconstruct from what it sees? Cosine similarity of the reconstruction to the best-matching real record | One patient's gradient: 1.000 (exact). One hospital's update: 0.719. Regional secure sum: 0.504. One patient's gradient with DP: −0.421. Random baseline: 0.234 |

How to read these:

- A single patient's gradient gives away that patient's record exactly. That is why updates must never be seen individually.
- On the demo network a regional sum is less revealing than one hospital's update, and DP noise destroys the reconstruction. The sum and the update are scored against different patients, though (the region's and one hospital's), and the best cosine grows with their number: on docs/22's six hospitals the sum scores higher (0.772 against 0.666; [docs/22](22-how-it-works.md#7-audits-attacking-our-own-training-to-test-the-privacy-claims)).
- The no-noise run is the auditor's self-test: if it had found nothing with noise off, the audit would be too weak to trust.
- The bound is the paper's one for (ε, δ)-DP (Corollary 5.4), the guarantee DP-SGD claims. A mechanism that is only (ε, δ)-DP can get more guesses right than the pure-DP binomial allows, so a pure-DP bound could accuse a correct implementation: for one that leaks each canary with probability δ = 0.05, the pure bound claims more than its true ε = 1 with probability 0.080, above its 5%, and the (ε, δ) bound with probability 0 (`test_one_run_bound_holds_for_approximate_dp`). At δ = 1e-5 the two differ by about 0.001.
- The canaries used to be 500 of ±4 in every feature. Fewer, nearer the patients, are memorised more: with noise off, the mean bound over 5 draws of the canaries rose from 0.79 to 1.76 on the demo network and from 0.75 to 1.30 on the test network (seed 0: 0.958 to 1.63, and 0.43 to 1.39). Either change alone gave 1.12 to 1.23 and 0.96 to 0.97. Random labels scored by margin, as in the paper, did about as well on the test network and worse on the demo network (paired with all-death labels over 5 other draws: 1.48 against 1.39, and 1.21 against 1.54), so the canaries keep their one label.
- Canaries in the input, scored on the final model only, are the weakest setting in the paper, so that audit's bounds are loose. The white-box audit puts its canaries in the gradients instead (the paper's Dirac canaries). Each has its own coordinate, which no patient's gradient touches and no prediction depends on, so its score is its pushes plus the optimizer's noise in that coordinate, nothing else. It checks the noise a node actually adds (its `os_gaussian` and `OSNoiseDPOptimizer`), the scaling and the number of steps against the ε the accountant reports. It does not check the sampler: the auditor draws the canaries' own joins at the rate the accountant assumes, so `OSPoissonLoader` stays covered by its own tests. Nor does it check the clipping: no patient's gradient reaches the canaries' coordinates, so a node that doesn't clip its patients' gradients at all gets exactly an honest node's result ([docs/22](22-how-it-works.md#7-audits-attacking-our-own-training-to-test-the-privacy-claims)). Its power: in a simulation of the canaries' scores (100 audits per setting, hospitals of 150 and 400 training patients, 60 epochs), a node adding a quarter of its claimed noise at ε = 1 gave bounds of 1.7 to 2.1 (5th to 95th percentile), always caught, but one adding half gave 0.7 to 1.05, caught only 5 to 12% of the time. The test breaks the hook five ways (not attached, unscaled, scaled twice, joining at a quarter of the rate, scores read one coordinate off) and fails each time.

## DP synthetic data (E12)

In E12 each hospital releases one synthetic copy of its training patients. The counts behind it (per class, per feature bin) get Gaussian noise from the analytic Gaussian mechanism with L2 sensitivity √75 (one patient touches one bin of each of 74 features plus one class count), so each hospital's release is (ε, δ)-DP at the patient level. Training on the synthetic rows is post-processing. The second synthesizer (pairwise marginals on a fixed public tree) measures a different set of tables: the class counts plus one table per feature against its parent in the tree. A patient again touches 75 cells, so the sensitivity is √75 and the noise at a given ε is the same. The tree is built from the feature names alone, so choosing it costs no budget. See [docs/19](19-synthetic-vs-federated.md).

## Hospital policies

Each hospital can state its own limits in a policy file: maximum training ε, whether DP is required, the smallest secure-aggregation group, a budget for count queries, the smallest releasable count. Refusals go into the ledger. See [docs/18](18-policy-and-query.md).

## Threat model and limits

- **In scope:** honest-but-curious regional aggregators and national coordinator; outside attackers querying the released model; outside attackers on the network between hospital nodes and the coordinator (mutual TLS, [docs/17](17-networked-federation.md#authentication-mutual-tls)).
- **Out of scope:** malicious hospitals (poisoning), collusion beyond the thin-region case, side channels, a stolen coordinator or node private key.
- **Normalisation statistics** are protected by secure aggregation but are not DP; the ledger says so.
- **Cross-site patients:** a patient at k hospitals can lose up to k·ε. `crosssite-check` measures how common this is on real eICU.
