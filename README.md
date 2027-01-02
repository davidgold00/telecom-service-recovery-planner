# Telecom Service Recovery Planner

**A retention team can investigate only one in five active accounts. Which ones should it review before they leave?**

A telecom manager uses this research prototype to prioritize a limited review queue, examine recorded service signals, and compare an investigation, retention-contact review or monitoring. It combines constrained predictive ranking, calibrated risk estimates and an evidence-bound review assistant. No customer is contacted or automatically offered a discount.

## What the real-data replay found

On held-out active accounts from UCI's Iranian Churn dataset, the machine-learning challenger identified **25 of 25 subsequent churn cases in 95 review slots**, versus **21 of 25** for the strongest simple policy chosen before testing. It captured four additional cases at the same 20% review budget (+19.0% relative), surpassing the 10% research target. This warrants a larger independent test, not deployment.

| Frozen policy | Review slots | Observed churn captured | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|---:|
| Complaint-first, then low calling activity | 95 | 21 | 22.1% | 84% | 0.613 |
| Regularized logistic regression (selected baseline) | 95 | 21 | 22.1% | 84% | 0.778 |
| Histogram gradient boosting | 95 | 25 | 26.3% | 100% | 0.861 |

The two model queues shared 64 review positions. The challenger captured every case captured by logistic regression plus four more. Paired group bootstrap interval for the fixed-queue difference: **+1 to +8 churn events** (95%, conditional on these realized selections, not overall model-fitting uncertainty). Brier error for calibrated probabilities was 0.01615 versus logistic's 0.01993. A lower Brier score is better; this is not proof of reliable calibration across future cohorts.

Only 25 churn events were observed in test; the perfect recall is not expected to repeat automatically. The study identifies eventual churn, not prevented churn, service failure diagnoses, causal intervention effects, or profit. Even the challenger queue has 70 customers who did not churn. All numbers and candidate tuning records are in [results.json](results.json); see [protocol.md](protocol.md) for the frozen design.

## Data and the prediction period

Source: [Iranian Churn, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), donated 2020, CC BY 4.0. The 3,150 original records were randomly collected over a year from an Iranian telecom company. The nine-month feature window ends before the month-12 churn label (three-month planning gap). No dated account IDs or real contact histories are supplied. This is a customer-group holdout, not a prospective or time-based trial.

Only the 2,368 reported-active accounts qualify (125 subsequent churn events). The remaining 782 records are excluded; 370 of those churned and would make a mixed-status study misleading for this decision. Nine inputs: call failures, complaint flag, subscription length, ordinal charge code, seconds of use, frequency of calls/SMS, distinct called numbers and tariff plan. Status defines eligibility only, and age, age group and undocumented Customer Value are excluded from training. The charge field is an ordinal code, not dollars. No raw customer rows, model weights or private contact data are committed.

Group exact feature duplicates before splitting: 2,157 distinct included-feature patterns, two groups with conflicting labels retained. Freeze five stratified group folds; train 1,420 customers (75 churn), tune/calibrate 473 (25), test 475 (25). No group crosses partitions. Tune the logistic regularization/log transformations and the boosting grid only on validation. Logistic and complaint-first each captured 22 validation cases; logistic had stronger average precision (0.801 vs 0.689), so was chosen as the primary comparator. Boost captured 24 on validation. The final chosen models are raw-standardized L2 logistic (C=0.1) and 3-leaf boosting (L2=2); both calibrated using a monotonic sigmoid on tuning scores, independently of test. All three queues get the same integer review budget.

## Try the workflow

### 1. Offline review (no data download or dependencies)

```sh
python review.py
python review.py --mode manual
```

The built-in demo is a **fictional** account with a supplied illustrative churn risk of 35%, complaint and four recorded failures. The rules recommend service investigation rather than claiming that connectivity caused churn. With assumed contact cost 8 monetary units, retained incremental margin 100 and a conditional save rate of 25% among would-be churners, the hypothetical net per attempted contact is 0.75 units. The break-even conditional save probability is 22.86%. These are calculations on assumptions, not observed campaign economics. If the break-even rate exceeds 100%, the assumed contact cannot break even.

The optional local AI chooses among allowed actions and exact evidence IDs. It cannot change the score or review budget, generate unverified claims or execute actions. A verifier rejects unknown IDs, unapproved actions and free-form proposals. If Ollama is unavailable or returns invalid data, the full manual card remains available and **no model proposal** is reported.

```sh
# Requires a running local Ollama server and preinstalled model.
python review.py --mode model --model qwen2.5:3b
```

### 2. Replay the benchmark and score a fictional cohort

Python 3.12; install the pinned environment once. The benchmark downloads the original small public zip, checks the SHA-256 and processes it in memory.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py > reproduced-results.json
diff -u results.json reproduced-results.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python score_queue.py example-cohort.json
python -m unittest -v
```

For offline reproduction, download the [publisher zip](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip) separately and pass `--archive PATH` to either benchmark or score_queue. The SHA-256 check rejects revised archives. The example cohort contains five deliberately fictional feature objects and selects exactly one review; use `--mode manual` or `--mode model` for the same queue. The local-cohort command uses the frozen fit/tune policy, assumes all submitted accounts are active at decision time, and emits selected review cards with local array positions, never account identifiers. Do not supply customer records to an external service. These scores are research only; the original historical source does not establish validity for a different operator or date.

## AI contribution and limits

The local reviewer connects only to the loopback Ollama endpoint. It ignores environment proxies, rejects redirects and limits response size to 1 MiB; on failure the manual evidence card remains available.

An additional real CPU inference smoke test on the fictional review case used Qwen2.5-0.5B-Instruct Q4_K_M via llama.cpp b13733. The response contained an invalid action/citation structure; the verifier rejected it and retained the manual evidence. This tests safe fallback on one case, not model accuracy, review time or churn prevention.

The predictive ranking result is a measured gain on this retrospective cohort. The language-model review is a different component. It is available through a local-only endpoint and its output is constrained to an action and required evidence IDs. The local service was unavailable during this run, so no LLM accuracy, speed or incremental value is claimed. Twelve automated checks passed, covering grouped split, fixed capacity, paired comparison, break-even guards, evidence validation and provider failure. The benchmark reproduced byte-for-byte; the local queue and offline review entry points were exercised.

The next test should allocate the same independently adjudicated anonymized cases across manual and AI-assisted review, randomized and counterbalanced, and measure median time and correct disposition/evidence. Require 20% faster at equal accuracy. Aggregate call failures do not establish root cause; contact decisions require human judgment, applicable consent, actual margin and an experiment that measures retention response. No actual service recovery, incentive allocation or intervention is tested here.
