# 12. Running on real eICU-CRD (your own machine only)

## Rules first (PhysioNet credentialed DUA)

- **Every person who touches eICU rows needs their own PhysioNet credentialing** (CITI "Data or Specimens Only Research" training, a supervisor as reference, a signed DUA). Sharing data within a team or class is not permitted.
- **Never send credentialed rows, or anything derived from them, to an online service or AI assistant.** That includes ChatGPT, Claude, Copilot Chat, shared Colab notebooks with outputs, and remote-desktop or "computer use" assistants that can read your screen or files. AI tools may see code and synthetic data only. Local LLMs are fine.
- **Run the real-data steps yourself, in your own terminal**, not through an AI agent or remote shell.
- **Keep outputs out of git and out of cloud-synced folders** (iCloud, Dropbox, Google Drive, OneDrive, Desktop, Documents).
- **Only `shareable_summary.md` may leave your machine.** If something crashes, reproduce it on the open eICU demo or the synthetic fixture before asking for help, because tracebacks can contain data values.

`harmonifl gate-report --out OUT` after step 2 writes `gate_report.md`: how many hospitals fail each quality check, with no training and no model results. Whether the team may share it is still to be decided (#25).

## Validate on the open eICU demo first

The eICU demo (ODbL) has the same schema. Its stays are spread over many hospital ids, so use `--min-stays 1` and treat it as a schema check, not an experiment.

## Run

```bash
bash scripts/run_local_eicu.sh /path/to/eicu-crd/2.0          # output: ~/harmonifl_private/eicu
```

For a first look, put `SEEDS=1` in front: `SEEDS=1 bash scripts/run_local_eicu.sh ...`. Running it again without `SEEDS` keeps the finished harmonisation and redoes steps 3 to 5 with 5 seeds.

The script refuses output folders inside the repository or in cloud-synced locations, checks the five input tables exist, then runs the steps below. A sixth file, `diagnosis.csv.gz`, is optional: only [counts by diagnosis](18-policy-and-query.md#counts-by-diagnosis) need it. To add it after a finished run, build a second network with `harmonifl harmonize-eicu` and a new `--out`. Running this script again would repeat the training too.

0. `harmonifl preflight-eicu --eicu-dir DIR --out OUT`: before the long staging step, checks that each table has every column step 2 reads (it reads only the header line), that the disk holding OUT has 10 GiB free and that the machine has 8 GiB of memory. Both figures come from the [full-size rehearsal](#what-the-preflight-asks-for), which puts the run at eICU's size, extrapolated, at most about 6.4 GiB of disk and under 5 GiB of memory; to change them, set `MIN_FREE_GIB` or `MIN_MEMORY_GIB` before the command (`MIN_MEMORY_GIB=6 bash scripts/run_local_eicu.sh ...`). Its messages name only expected columns and sizes, never a value from the files.
1. `harmonifl crosssite-check --eicu-dir DIR`: one aggregate number, how many patients have stays at more than one hospital. It decides whether the cross-site composition experiment is possible.
2. `harmonifl harmonize-eicu --eicu-dir DIR --out OUT --min-stays 500`: stages the large tables to Parquet (in-scope labs only, −24 h to +48 h around ICU admission, each 5-minute vital labelled with its hour) and builds one OMOP database per hospital with at least 500 stays, from that hospital's hourly vital medians. DuckDB's temporary files go to `OUT/network/staging/tmp`, not the folder you run the script from. On synthetic data, building the databases took about 1 s per 1,000 stays, and the step's memory follows the largest hospital, not the size of the files, and grows little with it: under 1.8 GiB at both sizes tried and for a single hospital of 10,000 stays ([full-size rehearsal](#full-size-rehearsal-synthetic-data)).
3. `harmonifl calibration --out OUT --seeds 5`: E13, the core study ([docs/21](21-calibration-study.md)): what patient-level DP costs each hospital in calibration and ranking, and what each can repair on site. It runs before the suite so the main result is in hand even if the long suite stops. Per-hospital values go only to `OUT/calibration_hospitals_PRIVATE.json`. On synthetic data with a tenth of eICU's stays, one seed took 7 minutes on 2 cores, most of it choosing learning rates on a public synthetic network, which takes as long at any size ([full-size rehearsal](#full-size-rehearsal-synthetic-data)).
4. `harmonifl suite --out OUT --seeds 5 --no-faults --no-audits`: E1–E7 and E9–E12 without fixture-only audits. The quality gate excludes failing hospitals from every arm (`--no-gate` to inspect). On synthetic data with a tenth of eICU's stays, one seed took 8 minutes on 2 cores, about half of it choosing the DP arms' learning rates on the public synthetic network, which takes as long at any size but is repeated for every seed ([full-size rehearsal](#full-size-rehearsal-synthetic-data)).
5. `harmonifl share --run OUT`: writes `shareable_summary.md` with aggregates only (no per-hospital counts, no rows, small cells suppressed): every arm's AUROC, AUPRC, worst-hospital AUROC, calibration slope and intercept, Brier score and ECE, and each federated arm's differences from centralised training, seed by seed ([docs/10](10-experiments-and-results.md#protocol)), followed by E13's `calibration_study.md`. Every hospital average and interval in E13 rests on at least 4 hospitals; one resting on fewer is shown as n/a, because with 3 or fewer the end of a 95% interval can be one hospital's own value. On the same synthetic data it took 5 s.

For a one-seed rehearsal, set `SEEDS=1` before the script command and choose a separate output directory. The default is five seeds. The runner disables fault injection and synthetic-fixture audits on external registries.

### If a step fails, or you run the script again

- A step's errors go only to `OUT/logs/<step>.log`, because error messages can quote data values. The screen says which step failed and, for a Python error, its type (for example `MemoryError`), never its message. Read the log on your machine only.
- Run the same command again to carry on. The script skips a step that already finished with the same command (a step that finished has `OUT/logs/<step>.done`) and shows its saved output (`OUT/logs/<step>.out`). Steps 2–5 depend on each other: once one runs again, the ones after it run again too. Steps 0 and 1 are checks that nothing later depends on.
- To redo a step, delete its `.done` file.
- A suite that didn't finish leaves its ledger behind. Running step 4 again moves it to `OUT/logs/ledger.unfinished.<time>.jsonl`, so the privacy statement covers only the run that finished.

## Full-size rehearsal (synthetic data)

What the script needs at eICU's size, measured on synthetic files in the eICU layout: steps 0–2, whose cost grows with the size of the files, at two sizes; steps 3–5 at ×1 with one seed; and step 3 at ×2, to check how its time grows with the training patients. The preflight's thresholds come from these measurements ([below](#what-the-preflight-asks-for)).

**How.** `scripts/run_local_eicu.sh` as written, with a stand-in `harmonifl` that ran each real command and recorded its wall time, its peak memory (maximum resident set size; the preflight, which reads only header lines, peaks at 855 MiB, mostly loading the package) and the size of the files under `OUT/network`, sampled every 0.25 s so that a spill would show. Machine: a cloud container with 2 CPU cores and 7.8 GiB of memory (so `MIN_MEMORY_GIB=4`), DuckDB 2.0.1. Data: `synth.SynthConfig(stays_per_hospital=(150, 3000), vital_interval_min=5)`, that is 5-minute vitals as in eICU and a mean of about 950 stays per hospital (eICU averages 966), with the default 22 hospitals (×1, seed 0) or twice as many in each region (×2, seed 1).

| | Hospitals | Stays | vitalPeriodic rows | lab rows | vitalAperiodic rows | Files (gzip) |
|---|---|---|---|---|---|---|
| ×1 | 22, of which 13 have ≥ 500 stays | 20,828 | 9.8 M | 0.61 M | 0.29 M | 141 MB |
| ×2 | 44, of which 29 have ≥ 500 stays | 44,463 | 20.7 M | 1.29 M | 0.61 M | 300 MB |
| eICU-CRD 2.0 | 208 | 200,859 | 146.7 M | 39.1 M | 25.1 M | not measured |

eICU's stays and hospitals are from [Pollard et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6132188), its row counts from the [MIT-LCP schema listing](https://lcp.mit.edu/eicu-schema-spy/). ×2 has 22% of eICU's stays but 14% of its vitalPeriodic rows and 3% of its lab rows, because the generator writes vitals for the first 48 hours only and a short lab panel, while eICU's files hold whole stays and every lab. eICU's tables also have more columns (vitalPeriodic 19, the synthetic one 10).

**Measured** (with the fix below):

| Step | ×1 | ×2 |
|---|---|---|
| 0 preflight | 0.0 s, 855 MiB | 0.0 s, 856 MiB |
| 1 cross-site check | 0.1 s, 911 MiB | 0.1 s, 919 MiB |
| 2 staging, all five tables | 4.6 s (vitalPeriodic 3.9 s) | 9.8 s (vitalPeriodic 8.8 s) |
| 2 per-hospital OMOP databases | 19 s for 18,846 stays | 39 s for 40,193 stays |
| 2 peak memory | 1,426 MiB | 1,795 MiB |
| 2 files under `OUT/network` (peak = final: no spill) | 225 MiB | 486 MiB |
| Script, steps 0–2 | 36 s | 61 s |

**What broke, and the fix.** Staging took vitalPeriodic's hourly medians in one GROUP BY over the whole table, so its memory grew with the table: the staging process peaked at 1.1 GiB at ×1. To see what eICU's 146.7 M rows would do on a laptop, staging ×1 ran under a DuckDB memory limit cut by the same factor as the rows (15). For a 16 GiB machine, where DuckDB allows itself 12.8 GiB (80% of memory, its default), that is 874 MiB: staging passed, but spilled 5.8 GiB to disk, which at eICU's size would be about 87 GiB if the spill grows with the rows, more than the 40 GiB the preflight asks for. For an 8 GiB machine (437 MiB) it failed with `OutOfMemoryException` after spilling 3.2 GiB; at 811 MiB it failed after spilling 8.5 GiB. This assumes memory grows in proportion to the rows in the window; the share of eICU's rows inside −24 h to +48 h isn't known here. Staging now copies the rows with their hour, a streaming copy, and each hospital's query takes its own hourly medians, so the memory follows the largest hospital. Staging ×1 now passes without spilling under limits of 811, 410 and 191 MiB (0.7 GiB peak with no limit), and all of step 2 at ×1 runs under 191 MiB. The databases are unchanged: on ×1 the old and the new code wrote the same 5,217,398 rows (persons, visits, ICU stays, measurements, deaths) in all 13 hospitals, and `test_hourly_vital_medians_are_taken_per_hospital` checks the medians against pandas and fails on the old code. The cost: the staged vitalPeriodic file is 9 times larger (59 MB instead of 6 MB at ×1), and each hospital's query reads all of it, 0.2 s per hospital at ×2, whether its stay ids sit together or are spread over the whole file.

**At eICU's size** (extrapolated from the two sizes, not measured):

- Staging: 2.3–2.5 M vitalPeriodic rows a second at both sizes, so about 1 minute for eICU's 146.7 M rows, more for its wider rows; lab and vitalAperiodic at their own rates add 30–40 s. Expect a few minutes.
- Per-hospital databases: 0.96–1.02 s per 1,000 stays, so at most about 3.4 minutes for 200,859 stays at the synthetic rows per stay, plus up to 1.4 s per hospital (0.2 s × 146.7 / 20.7) for reading the staged vitals, under 5 minutes for 208 hospitals. eICU has more lab rows per stay, so expect more.
- Memory: staging no longer grows with the files. Building a database grows with the hospital, but little: a network of one hospital with 9,974 stays, three times ×2's largest (3,086; ×1's had 2,477), peaked at 1,689 MiB, below ×2's 1,746 MiB in the same session ([what the preflight asks for](#what-the-preflight-asks-for)). eICU's largest hospital isn't known here.
- Disk: about 11 MiB per 1,000 stays at both sizes, so roughly 2.1 GiB for eICU at the synthetic rows per stay, more with eICU's lab rows; nothing spilled.

**Step 3, E13** (measured at ×1 only, with one seed: the stand-in changed the script's `--seeds 5` to `--seeds 1`). The files were made again with the same settings; step 2 again built 13 hospitals and 225 MiB under `OUT/network`, and all 13 passed the gate, with 8,385 training patients between them.

| | ×1, one seed |
|---|---|
| Wall time | 433 s |
| Before the first arm finished (344 s) | loading the package (4 to 6 s), the gate and cohorts of the 13 hospitals from their OMOP databases (4.4 s), then about 330 s building the proxy network and trying learning rates on it, then the local-only arm |
| The six arms of one seed | local-only 6.6 s (timed on its own afterwards), no DP 8 s, clipping only 15 s, ε = 8 29 s, ε = 3 19 s, ε = 1 15 s: 93 s, or 11 s per 1,000 training patients |
| Peak memory | 1,162 MiB, below step 2's; the preflight, which loads the package and reads only header lines, peaked at 875 MiB in the same run |
| Added on disk | 151 MiB, all of it `OUT/proxy_network`; the results are a few kilobytes |

The proxy network is `synth.SynthConfig(seed=1000)`, public synthetic data, so tuning on it costs no privacy and takes as long whatever the real data. E13 tries 3 learning rates for each arm without clipping and 4 for each clipped arm, 22 runs in all, once, before the first seed.

**Since December 25** the script also trains every private arm at clip norm 5: ten arms instead of six, and 46 learning-rate runs instead of 22. On a synthetic network close to ×1 (13 hospitals, 6,698 training patients), one seed took 410 s on 2 cores, including the learning-rate search. That session's machine may have been faster than the one timed here, so compare the two with care.

**Step 3 at ×2** (one seed, the same way, in a later session on a machine of the same kind). The ×2 files were made again (44,463 stays); step 2 again built 29 hospitals (58 s, 1,746 MiB, 486 MiB under `OUT/network`), and all 29 passed the gate, with 17,844 training patients between them, 2.13 times ×1's 8,385. Step 3 took 375 s, peaked at 1,179 MiB and added the same 151 MiB (`OUT/proxy_network`). Its first arm finished at 263 s, against 344 s at ×1, although before it only loading the hospitals grows with the size: this session ran faster, so its times can't be set against the ×1 table above. To compare the two sizes, the six arms of one seed ran again in this session, at ×1 then ×2, twice, as `calstudy.run`'s loop runs them (training, scoring, per-hospital rows), with the learning rates step 3 had chosen; these come from the proxy network alone, so they are the same at both sizes.

| Arm (two runs each) | ×1: 13 hospitals, 8,385 training patients | ×2: 29 hospitals, 17,844 training patients |
|---|---|---|
| local-only | 4.7 s, 4.6 s | 11.6 s, 8.1 s |
| no DP | 5.3, 3.7 | 13.4, 11.8 |
| clipping only | 11.0, 10.1 | 21.5, 21.6 |
| ε = 8 | 18.6, 17.0 | 47.2, 39.3 |
| ε = 3 | 10.6, 11.0 | 24.3, 29.1 |
| ε = 1 | 12.0, 8.9 | 25.0, 20.5 |
| Six arms | 62.3, 55.2 | 143.1, 130.6 (2.30 and 2.37 times ×1) |
| Peak memory (the hospitals and six arms, no proxy network) | 1,065 MiB, 1,064 MiB | 1,119 MiB, 1,106 MiB |

A single arm's time varies a lot from run to run (no DP at ×2: 8.4 s within step 3's own run, where the five arms after local-only took 8.4, 18.9, 37.0, 26.5 and 19.8 s, and 13.4 and 11.8 s here); the six together vary less. Time per seed grew 2.30 to 2.37 times for 2.13 times the training patients: about in proportion, a little faster. The hospitals grew 2.23 times, so the two causes can't be told apart here. Memory hardly grew: 42 to 54 MiB more for 9,459 more training patients.

At eICU's size (extrapolated, not measured):

- Five seeds at ×1: 433 s + 4 × 93 s, about 13.5 minutes.
- Time per seed grows with the training patients: each arm makes a fixed number of passes over every hospital's training patients, in batches of a fixed size (`fl.run`). eICU has 200,859 stays, 10.7 times the 18,846 that ×1 built; only the stays in hospitals with at least 500 get built, so the factor is smaller. If its cohort is the same share of its stays as here and time grows in proportion, a seed takes at most about 16.5 minutes and five seeds at most about 83 minutes, plus the same 5.5 minutes of tuning: under 1.5 hours. If it grows as it did from ×1 to ×2 (2.33 times for 2.13 times the patients, as the patients to the power 1.1), a seed takes at most about 21 minutes and five seeds under 2 hours. How it grows with the number of hospitals on its own isn't known (13 and 29 here; eICU has 208, of which only those with at least 500 stays are built).
- Memory: at ×2 the hospitals and six arms took 4 to 6 MiB more per 1,000 more training patients, so at eICU's size (at most about 90,000) at most about 0.4 GiB more than ×2's 1,179 MiB: about 1.6 GiB. (The earlier estimate, 3.8 GiB, assumed that everything above the package's 875 MiB grows with the patients.)
- Disk: the same 151 MiB at any size.

**Steps 4 and 5, the suite and the summary** (measured at ×1 only, with one seed: `--seeds 1` instead of the script's 5). Each command ran on its own, as the script runs it, under the same measurements (wall time, maximum resident set size, files under `OUT` sampled every 0.25 s). The files were made again with the same settings (94 s); step 2 again built 13 hospitals (29 s, 1,421 MiB, 225 MiB under `OUT/network`), and all 13 passed the gate. Then `OUT/proxy_network` was built as step 3 builds it (26 s, 151 MiB), so the suite found it there, as it does after step 3. E13 itself didn't run, so the summary has no E13 part.

| Step 4 | ×1, one seed |
|---|---|
| Wall time | 482 s |
| Until E1 finished (24 s) | loading the package, the gate and cohorts of the 13 hospitals and of the 22 proxy hospitals, the feasibility counts, then E1's three learning-rate trials |
| E2–E5 and E10, no DP (every learning-rate trial on the hospitals' own validation patients) | 51 s: E2 8.5 s, E3 13 s, E4 14 s, E5 with E10 16 s |
| E6, E7 at ε = 1, 3 and 8, E9 merge and keep, with E11 (each tries 3 learning rates on the proxy network, then trains once on the hospitals) | 342 s: E6 56 s, E7 34, 50 and 97 s, E9 53 s each. The six private runs took 78 s of it (10 to 19 s each); the other 264 s went on the trials on the proxy network, then recalibration and evaluation (about 2 s an arm, judging by the arms without DP). A larger ε took longer, as in step 3 |
| E12 (4 references, 2 synthesizers at 3 values of ε) | 7 s |
| Audits (two one-run audits, the gradient-inversion probe, LiRA with 8 models with and without DP; once, not per seed), then writing results and figures | 58 s |
| Peak memory | 1,241 MiB, between step 3's 1,162 MiB and step 2's 1,426 MiB |
| Added on disk | about 1 MiB (results, ledger, figures, two models). If step 3 hasn't built `OUT/proxy_network`, the suite builds it: 26 s and 151 MiB more |

Step 5 took 5.2 s and 971 MiB, nearly all of it loading the package, and wrote an 8 KB summary with no hospital id in it.

Unlike E13, which chooses its learning rates once, the suite tries 3 learning rates for each of E1–E7 and E9 in every seed: the arms without DP on the hospitals' validation patients, the DP arms on the proxy network.

At eICU's size (extrapolated, not measured):

- Five seeds at ×1: every arm, its learning-rate trials and E12 run again for each seed; the audits run once. At most 5 × 424 s + 58 s, about 36 minutes.
- Per seed, what grows with the training patients: E1–E5 (75 s, start-up included), the six private runs (78 s), their recalibration and evaluation (about 15 s) and E12 (7 s), about 175 s in all. The other 250 s or so, the trials on the proxy network, don't grow. With the same factor of at most 10.7 as for step 3, a seed takes at most about 35 minutes (175 s × 10.7 + 250 s), five seeds at most about 3 hours, and the audits at most about 10 minutes more (58 s × 10.7). The suite wasn't timed at ×2. Its arms train as E13's do (`fl.run`); if they grow as E13's did from ×1 to ×2 (a factor of about 13.6 instead of 10.7), a seed takes at most about 44 minutes, five seeds at most about 3.6 hours and the audits about 13 minutes.
- Memory: if everything above the 875 MiB that loading the package takes grew with the patients, about 4.7 GiB; less, since part of it is the proxy network's cohorts, and E13's arms grew far less than that from ×1 to ×2 (step 3).
- Disk: a few MiB more.
- Step 5 reads only the results: seconds at any size.

Adding up the estimates, the whole script on 2 cores at eICU's size: well under an hour for steps 0–2, 1.5 to 2 hours for step 3, 3 to 4 hours for step 4 and seconds for step 5, so at most about 5 hours if time grows in proportion to the training patients and about 6 if it grows as it did from ×1 to ×2, more than half of it the suite.

### What the preflight asks for

10 GiB of free disk and 8 GiB of memory, from the measurements above (until this rehearsal, placeholders of 40 and 16 GiB):

- **Disk.** The most any run here wrote was 637 MiB, at ×2: 486 MiB under `OUT/network` and the proxy network's 151 MiB; nothing spilled. At ×2 the staged files were 119.5 MiB of vitalPeriodic, 7.5 MiB of lab, 2.2 MiB of vitalAperiodic and 1.1 MiB of patient, and the hospital databases 355.6 MiB, whose 11.1 M rows were 74% hourly vital medians, 15% blood-pressure readings from vitalAperiodic, 10.5% labs and 1% the other tables. Scaling each part by eICU's rows of the table it comes from (vitalPeriodic 7.1 times ×2's, lab 30, vitalAperiodic 41, patients 4.5; an overestimate where staging drops rows outside −24 h to +48 h or outside the lab panel) gives about 1.1 GiB of staged files and 5.1 GiB of databases, so with the proxy network and the results at most about 6.4 GiB. 10 GiB leaves room for that estimate being low and for DuckDB's spill folder, which stayed empty here.
- **Memory.** No step peaked above 1.8 GiB at either size. Steps 3 and 4 hold every hospital's cohort at once: extrapolated, about 1.6 GiB for E13 and at most about 4.7 GiB for the suite at eICU's size (above). Step 2 builds one hospital at a time, and a larger hospital added little: a network of one hospital with 9,974 stays (4.6 M vitalPeriodic rows), three times ×2's largest, peaked at 1,689 MiB, below ×2's 1,746 MiB (largest hospital 3,086 stays). So what grew from ×1 (1,283 MiB in the same session) to ×2 wasn't the largest hospital; probably DuckDB kept more of the larger files in memory, as it may up to 80% of the machine's by default (step 2 at ×1 ran within a DuckDB limit of 191 MiB). eICU's largest hospital, and its lab and blood-pressure rows per stay inside the window, which are more than the synthetic ones, aren't known here. 8 GiB covers every measured peak and both extrapolations with room. On a smaller machine, set `MIN_MEMORY_GIB`: a step that runs out of memory stops and the screen names it, and the script carries on from that step when run again.

## What to look at afterwards (in the shareable summary)

- E13: each of [docs/21's six hypotheses](21-calibration-study.md#hypotheses-written-before-any-run-on-real-eicu), held or not, read off its tables.
- How many hospitals the quality gate excluded and which checks failed most. Real-data thresholds are uncalibrated defaults.
- Whether flat FL still matches centralised training.
- The privacy–utility curve and worst-hospital AUROC.
- Calibration slopes (expected to be closer to 1 than on the synthetic network because there are far more deaths per feature).

## Install the data guard

```bash
ln -s ../../scripts/check_no_data.py .git/hooks/pre-commit
```

It blocks commits of data files (`.csv`, `.parquet`, `.duckdb`, `.ndjson`, …) outside `harmonifl/mappings/`.
