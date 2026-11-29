# Forecasting next-day glut onset with advance market information

The price-band benchmark trains two direct classifiers on the same historical
rows. It retains all observed training onsets and a deterministic quarter-sample
of negatives. Both models see the raw prices, arrival histories, and projected
reporting cohort. The candidate adds the modal price's position in the day's
range and the distance from the low, high, and midpoint to the commodity price
cutoff. The March 2–31 national validation population selects tree counts,
thresholds, and the candidate. Apply those decisions to April 2–30, a previously
used development window. All eligible rows contribute to each comparison.

## Reproduce

Use the pinned archive and dependencies from the [May benchmark](ONSET_COHORT_BENCHMARK.md).

```bash
export POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.benchmark_onset_cohort --prepare-only --write-market-keys \
  --archive data/external/agmarknet_full.csv --work-dir data/external/issued_signals
python -m scripts.benchmark_price_band --work-dir data/external/issued_signals \
  --output data/processed/onset_price_band_metrics.json
```

## Evaluate an authorized archive of advance notices

The alternative candidate accepts complete market–commodity forecast snapshots.
Each CSV row needs `state_name`, `market_center_name`, `commodity_name`,
`target_date` (YYYY-MM-DD), `issued_at` (ISO timestamp with UTC offset), and
the fields `expected_arrival_tonnes` and `buyer_demand_tonnes`. At least one
quantity must be observed. Use aggregate quantities and the time the snapshot
was first available to the forecaster. Omit personal identifiers. A later
revision needs its own issue timestamp and complete replacement snapshot.

For each target day the join takes the most recent snapshot available before
midnight in India. It retains every grade and variety in the evaluation,
including markets without a notice. The benchmark reports matched coverage and
the input file digest. The raw market archive provides report dates and the
backtest assumes day-end availability.

```bash
python -m scripts.benchmark_price_band --work-dir data/external/issued_signals \
  --notices data/external/advance_snapshots.csv --output data/external/notice_replay.json
```

The [e-NAM user guide](https://enam.gov.in/web/docs/eNAMMobileApp.pdf) describes
future buyer-demand listings. Its [public trading dashboard](https://enam.gov.in/trading-details)
reports realized arrivals and traded quantities. To evaluate advance notices,
the pipeline needs historical snapshots covering training, calibration and
evaluation. Independent verification also requires a later national daily
export with actual arrivals and modal prices by state, market, commodity,
variety and grade.

## Public price and market signals

The support-price candidate measures the gap between prices on the reporting
day and minimum support prices already announced for 17 exact commodity names.
The common-paddy reference uses the common rate. Local procurement and grade
eligibility remain unobserved. The benchmark also counts errors outside the
covered crops. Correcting every decision inside the covered crops while
freezing the others gives a diagnostic upper bound for that particular change.
[May 2025 kharif announcement](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2131983)
and [October 2025 rabi announcement](https://www.pib.gov.in/newsite/erelcontent.aspx?lang=2&reg=48&relid=276863).

A second candidate learns whether one market's price or arrival rank leads a
change at another market in the same state for the same commodity. It starts
with unpaired reports and refits peer selection at the start of each month
using only previous months' resolved outcomes. Up to three independent peers
contribute predicted changes on each forecast day.

A third candidate uses a 2024-vintage export of 1,901,416 state retail prices
from the Department of Consumer Affairs. It learns repeating half-month price
patterns from completed historical years. A regional onion, potato and tomato
basket can contribute on days when the exact commodity lacks a retail series.
The input CSV is pinned by SHA-256. [Retail price archive](https://ckandev.indiadataportal.com/dataset/price-monitoring/resource/45f8c494-03d2-46b5-aa1a-a5e3656c3da6).

Build a fresh work directory using the preparation command above. It assigns
category IDs in first-report order, breaks ties by name, and uses fixed-width
integers when hashing identities. This makes the sampled negative rows
independent of thread scheduling and the number of categories reported later.

```bash
python -m scripts.benchmark_price_band --work-dir data/external/issued_signals \
  --support-prices --output data/processed/onset_support_price_metrics.json
python -m scripts.benchmark_price_band --work-dir data/external/issued_signals \
  --market-leads --output data/processed/onset_market_lead_metrics.json
curl --fail --location --output data/external/retail.csv \
  'https://ckandev.indiadataportal.com/dataset/1a59d7e5-baf1-4c4a-b10f-55a6367f82f7/resource/45f8c494-03d2-46b5-aa1a-a5e3656c3da6/download/daily-retail-prices-of-essential-commodities.csv'
python -m scripts.benchmark_price_band --work-dir data/external/issued_signals \
  --retail-prices data/external/retail.csv --output data/processed/onset_retail_season_metrics.json
```

## Fresh national test data

On November 28, 2026 the India Data Portal new-source datastore ended on May
31. Its old-source datastore ended on October 26, 2025 and has no grade field.
A search of all 11 FreshRoute branches and GitHub releases found no later
national export. A June data.gov.in mirror retains variety, grade and prices
but has no arrival quantity. A November public Agmarknet extract has market
totals. Across the pinned archive, 111,486 of 125,490 market–commodity days
with multiple varieties or grades have different quantities across those rows.
Assigning the totals to each variety would change the reference labels.
[June mirror schema](https://subsets.io/datasets/agmarknet-prices) and
[public Agmarknet extract](https://github.com/herrrickshaw/india-mandi-arrivals).

## Neural rank forecasts

The multi-task network trains on previously resolved next-day outcomes. It
predicts three arrival-rank thresholds, three price-rank thresholds, two
alternate joint thresholds and the original onset label. The auxiliary outcomes
serve as training targets. Every forecast uses only today's or earlier inputs.
Training-only numeric scales and frequent category names are frozen in March
and April. March selects the checkpoint, blend weight and alert thresholds.
The complete April population supplies the development replay.

```bash
export POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
python -m scripts.benchmark_onset_multitask --work-dir data/external/issued_signals \
  --output data/processed/onset_multitask_metrics.json
```

March selected a 50/50 blend of the direct tree and the neural onset head
after ten epochs. It scored **46.95%** positive-class F1 on the full April
replay, compared with **45.98%** for the matched tree. It detected 6,080 of
10,378 onsets in 359,896 rows, with 39.17% precision and 58.59% recall.
Two independent archive builds produced byte-identical metrics, SHA-256
`5a538537b6bc9d2e6f3f8bd56a1d0386f11f938ac91b086872fbf106656afea1`.
Preliminary runs before stabilizing weighted ties ranged from 46.77% to
47.02%. The [rebuild-verified metrics](../data/processed/onset_multitask_metrics.json)
supersede those figures.

A second run used a different quarter of eligible negatives in each epoch
and exposed the network to all 1,334,463 eligible training rows. It
scored 46.9454% on April. The fixed-sample blend scored 46.9462% and had
higher March validation F1. April outcomes played no part in that selection.

```bash
python -m scripts.benchmark_onset_multitask --work-dir data/external/issued_signals \
  --rotating-negatives --output data/processed/onset_rotating_negatives_metrics.json
```

The first choice for fresh verification is June 2–30, 2026, the first complete
target month after the opened May benchmark with the same boundary-pair
convention. Before looking at that month's labels, freeze the candidate,
thresholds and complete national population. Require both quantity and modal
price at the five-key reporting grain and check source compatibility on known
overlap dates. If a different period becomes available first, designate its
dates before opening outcomes. A development replay cannot verify the 80% target.

## Rebuild and ensemble checks

Cold rebuilding the original direct benchmark changed a few weighted peer
ranks when float32 partial sums split a price or arrival tie. The variant
requested by `--write-market-keys` now accumulates weighted peer contributions
in float64 before constructing ties. Two independent builds of the pinned
archive produced identical projections for all 3,755,454 reporting rows.

The ensemble comparison fits separate neural forecasts of all nine rank and
event outcomes. March out-of-sample heads train the stacking model, and April
selects stack size and thresholds on the full population. March forecasts use
training outcomes through February 28. April forecasts use training outcomes
through March 31. The comparison includes the incumbent joint, price, arrival,
projected-cohort and CatBoost heads on both sides. To reproduce it, use the
CatBoost version pinned in the May benchmark and a fresh work directory.

```bash
export POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
python -m scripts.benchmark_onset_neural_stack --work-dir data/external/issued_signals \
  --output data/processed/onset_neural_stack_metrics.json
```

The additional neural heads increased **April validation F1 from 47.34% to
47.73%** across 359,896 eligible rows and 10,378 onsets. Average precision
moved from 45.60% to 45.67%. The same April labels selected each stack's tree
size and threshold, so the reported difference is for model selection.
[Ensemble metrics](../data/processed/onset_neural_stack_metrics.json).

A separate direct neural model used explicit calendar lags, including eight
prior reports from the weekday being forecast. It scored **46.92%** on April
with March-selected settings. The direct neural baseline replay was **46.95%**.
The calendar experiment reads each feature from its exact prior date and
leaves missing reporting days missing.
[Calendar metrics](../data/processed/onset_calendar_lags_metrics.json).

```bash
python -m scripts.benchmark_onset_multitask --work-dir data/external/issued_signals \
  --calendar-lags --output data/processed/onset_calendar_lags_metrics.json
```

The final stable-projection replays scored 46.02% for price bands, 45.94%
for leading markets, 46.13% for support-price features and 46.04% for historical
retail seasonality. Their matched control scored 45.98%. March selected
the control over support prices, which covered 1,964 of the 10,378 April
onsets. Making every covered decision correct while keeping the control's
other decisions fixed would give 55.81% F1 on this April diagnostic. The
stable-projection metrics supersede runs produced before fixing tied peer ranks.

## Reporting context

A matched comparison fitted both neural stacks on March 2–21, selected tree
size and thresholds on March 22–31, and replayed the frozen settings on all
359,896 April rows. The candidate added report counts, numbers of reporting
markets, distances around the existing arrival and price gates, within-crop
dispersion, and daily and weekly changes. These values come from all unpaired
same-day or earlier market reports.

April F1 was **46.60%** with the additional features and **46.70%** for the
control. Average precision rose from 45.16% to 45.29%.
[Reporting context metrics](../data/processed/onset_reporting_regime_metrics.json).

```bash
python -m scripts.benchmark_onset_reporting_regime --work-dir data/external/issued_signals \
  --output data/processed/onset_reporting_regime_metrics.json
```

## Prior-year market seasonality

This candidate estimates typical national arrival and price ranks for each
market and crop from the legacy Agmarknet export. It uses reports dated
January 1, 2024 through September 30, 2025, covering 10,068,609 market–crop–days.
The portal records a January 21,
2026 retrieval date for this history, before either stacking window.
Monthly and weekday profiles include five or more observed market days.
The model receives typical ranks, the historical joint gate rate, and the
distance between the current and typical ranks. Matching normalizes case,
spacing and the terminal APMC suffix within the same state and commodity.
Unmatched records keep their original inputs and remain in the comparison.
[Legacy archive source](https://ckandev.indiadataportal.com/dataset/agriculture-marketing/resource/21ecb9f0-7bf9-42d0-af24-df2e230e4a0a).

Use the legacy CSV with the cache built by the ensemble comparison. The
measured input was the original CSV header followed by bytes
1,900,000,000–4,233,268,612, with the first partial line removed. Its
SHA-256 is `e2b21ae17211684141613a2e4297d119677c9c4c1b8663a74e9e1018b6301e8f`.
The full export also includes all of the dates used by this benchmark.

```bash
POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 \
  python -m scripts.benchmark_onset_reporting_regime --work-dir data/external/issued_signals \
  --legacy-archive data/external/agmarknet_old.csv \
  --output data/processed/onset_legacy_season_metrics.json
```

Prior-year profiles matched 257,935 of 359,896 April rows. Settings selected
on March 22–31 yielded **46.76% April F1** with the profiles and **46.70%**
for the matched control. Average precision moved from 45.16% to 45.30%.
[Legacy seasonality metrics](../data/processed/onset_legacy_season_metrics.json).

## Conditional gate forecasts

The candidate estimates the low-price probability conditional on high arrivals,
and the high-arrival probability conditional on low prices. Earlier observed
outcomes determine the two training subsets. At prediction time each
conditional forecast is multiplied by the corresponding forecast marginal,
and all four scores enter a matched neural ensemble.

The added scores produced **47.72% April validation F1**, versus **47.73%**
for the neural control. Both scored 359,896 eligible rows with 10,378 onsets.
Average precision was 45.14% and 45.67%, respectively. March fit both
ensembles and April selected the tree count and threshold.
[Conditional gate metrics](../data/processed/onset_conditional_gates_metrics.json).

```bash
python -m scripts.benchmark_onset_conditional_gates --work-dir data/external/issued_signals \
  --output data/processed/onset_conditional_gates_metrics.json
```

## Frozen June scoring

The best neural validation stack and its matched incumbent are frozen for
June 2–30, 2026. The freeze command reads March and April prediction
components, verifies both published selections, and writes LightGBM models
and a manifest with both frozen gate thresholds and feature lists. Rescoring
the same April population from both serialized models reproduced the
47.73% neural and 47.34% incumbent validation F1. The neural model digest is
`6e8fce9d1923a2436b8809409247c36c89fd6377d5be202b4fb14f1aec7aa01a`.

```bash
export POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
python -m scripts.benchmark_onset_fresh freeze --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_neural_stack_metrics.json \
  --frozen-dir data/external/frozen_june
```

Use an independently audited national extension with the original CSV fields
and all report dates from June 1 through June 30. Verify market coverage,
quantity units, variety and grade grain, and day-end availability against the
tested archive. The score command checks the known archive digest, extension
schema, frozen model digest, and coverage of calendar dates. It refits the
component models with the same pre-April training cutoff and reports pooled
and daily test counts and metrics for both models. If a different later period becomes
available first, fix its dates with the freeze command before reviewing its
outcomes.

```bash
python -m scripts.benchmark_onset_fresh score \
  --frozen-dir data/external/frozen_june \
  --development-archive data/external/agmarknet_full.csv \
  --overlap-archive data/external/candidate_may25_31.csv --source-review data/external/source_review.json \
  --fresh-archive data/external/agmarknet_june.csv \
  --work-dir data/external/june_replay --output data/external/june_metrics.json
```

The scorer requires a separate May overlap export and a documented source review. [Preflight procedure](ONSET_EXPORT_PREFLIGHT.md).

The June score is pending a compatible source. ACROP publishes mandi-level
totals and advertises licensed research extracts with more detail. The
published extracts catalogue indicates that the provider confirms coverage
by date, market, variety, grade and quantity unit before delivery.
[ACROP research catalogue](https://acrop.app/commodity-data) and
[public reporting methodology](https://acrop.app/methodology).

The [frozen June manifest](../data/processed/onset_june_frozen_manifest.json)
records the model digest, validation digest, input digest, and target dates.
The latest India Data Portal check still returned May 31 for the new-source
resource, with zero entries for June 1. The separate PGCOPY resource was
unavailable through the catalogue endpoint.

## Ranking loss

A ranking-loss stack trained within state and target-date groups in March.
The groups are used in training. The model scores each April row individually
and uses the same national gate-specific threshold search as the neural
control. April selected the tree count and the depth of the ranked list the
training objective emphasizes.

The selected ranker yielded **47.29% April validation F1** versus **47.73%**
for the classifier, on the same 359,896 rows and 10,378 onsets.
[Ranking-loss metrics](../data/processed/onset_rank_stack_metrics.json).

```bash
python -m scripts.benchmark_onset_rank_stack --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_neural_stack_metrics.json \
  --output data/processed/onset_rank_stack_metrics.json
```

## Repeated reporting patterns

This experiment groups earlier normal-market rows by the current gates,
price and arrival rank deciles, and whether the last observed report changed
either value. The group estimates four probabilities for which values change
on the next report, together with the probability that each change pattern
coincides with an onset. Group estimates are shrunk toward pooled rates.
March fits the stack and April selects settings. Both stacks score the full
national cohort.

Added reporting-pattern features produced **47.68% April validation F1**,
compared with **47.73%** for the neural control.
[Reporting-pattern metrics](../data/processed/onset_reporting_changes_metrics.json).

```bash
python -m scripts.benchmark_onset_conditional_gates --work-dir data/external/issued_signals \
  --experiment reporting_changes --output data/processed/onset_reporting_changes_metrics.json
```

## Nearby markets

This run summarized at most eight distinct same-commodity markets within
125 km of each market on the forecast date. Nearby arrivals, prices,
national ranks and glut rates use distance weights and only that day's
unpaired reports. The stack also sees the difference between the local
report and the nearby average. Missing peer data remains missing. Its rows
stay in the national population.

March trained the stack and April selected tree count and thresholds.
Nearby-market features were available on 168,264 of 359,896 April rows and
covered 7,378 of 10,378 onsets. The full-population validation F1 was
**47.65%** versus **47.73%** for the neural control.
[Nearby-market metrics](../data/processed/onset_spatial_metrics.json).

```bash
python -m scripts.benchmark_onset_spatial --work-dir data/external/issued_signals \
  --cleaned-source data/external/issued_signals/cleaned.parquet \
  --benchmark data/processed/onset_neural_stack_metrics.json \
  --output data/processed/onset_spatial_metrics.json
```

A fresh source check again found May 31 as the latest date in the national
new-source datastore and zero June 1 records. The frozen June comparison
still awaits daily national quantities and prices at the original variety
and grade grain.

## Recent forecast errors

This run used the difference between a previously issued CatBoost onset
probability and its observed outcome. A forecast made on a given day can use
outcomes from forecasts issued through the previous day, under the archive's
day-end reporting assumption. The stack receives the historical sample
count and a shrunk mean of observed minus predicted probability across the
preceding 14 days for the entity, seven days for the state and commodity,
and one day for the commodity nationwide. The most recent eligible outcomes
enter the calculation by calendar date. An invariant test changes unresolved
outcomes and checks that earlier features stay identical.

March trained the stack. April selected tree settings and alert thresholds.
Recent errors yielded **47.72%** versus **47.73%** positive-class F1 for
the control across all 359,896 eligible April rows and 10,378 onsets.
[Forecast feedback metrics](../data/processed/onset_feedback_metrics.json).

```bash
python -m scripts.benchmark_onset_feedback --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_neural_stack_metrics.json \
  --output data/processed/onset_feedback_metrics.json
```

## Prior-year profiles with all March training dates

The previous March-selected replay suggested a small gain from seasonal
market profiles. With the entire March training window and model and
threshold selection on April 2–30, the profiles raised positive-class F1
from **47.73%** to **47.86%**. Average precision was 45.62% with profiles
and 45.67% without. The profiles matched 257,935 rows. All 359,896 April
rows and 10,378 onsets enter both scores.
[Full March seasonal metrics](../data/processed/onset_full_legacy_metrics.json).

```bash
python -m scripts.benchmark_onset_reporting_regime --work-dir data/external/issued_signals \
  --legacy-archive data/external/agmarknet_old.csv --full-march \
  --output data/processed/onset_full_legacy_metrics.json
```

## Seasonal profiles and two tree learners

Both learners receive predictions from the same out-of-sample neural and tree
models. CatBoost fits symmetric trees while LightGBM uses the published
control settings for each comparison. The selection window chooses CatBoost's
tree count, the fraction of each learner in the blend, and the gate thresholds.

| Features and training | Selection window | Control April F1 | Alternative April F1 |
| --- | --- | ---: | ---: |
| Existing features, March 2–21 | March 22–31 | 46.70% | 47.07% |
| Prior-year profiles, March 2–21 | March 22–31 | 46.76% | 47.41% |
| Prior-year profiles, March 2–31 | April 2–30 | 47.86% | 48.04% |

With profiles, both selection windows picked equal weights and 120 CatBoost
trees. The full-March candidate identified 5,709 of 10,378 onsets and raised
13,389 alerts over 359,896 April rows. Its precision was 42.64%, recall was
55.01%, and average precision was 46.10%. That row is development validation.
The previously opened May test and planned June test contributed no outcomes
to this comparison. [March-selected baseline features](../data/processed/onset_tree_blend_metrics.json),
[March-selected seasonal profiles](../data/processed/onset_seasonal_blend_metrics.json),
and [April-selected seasonal profiles](../data/processed/onset_full_seasonal_blend_metrics.json).

Build the legacy profiles using the full-March command above before running
the seasonal comparisons. The earlier sections reproduce the neural and
incumbent forecasts from the pinned development archive.

```bash
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_reporting_regime_metrics.json \
  --output data/processed/onset_tree_blend_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_legacy_season_metrics.json --seasonal \
  --output data/processed/onset_seasonal_blend_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_full_legacy_metrics.json --seasonal --full-march \
  --output data/processed/onset_full_seasonal_blend_metrics.json
```

A repeat rebuilt the profiles from the original historical CSV and retrained
the two learners from the saved March forecasts. The full-March metrics
matched byte for byte, with SHA-256
`c15abd61d373f7c89852f32452a82826a8a1e12ceefa35b72d9a45d655566e20`.

Adding the current state's, market's, commodity's, variety's and grade's
identifiers to the CatBoost learner yielded **47.80%** with April selection
and **45.97%** in the March-selected April replay. The corresponding seasonal
blends without those additional categorical inputs achieved 48.04% and 47.41%.
The comparison uses the same 359,896 April rows in both cases.
To reproduce, add `--market-categories` to each seasonal blend command above
and use a separate output file.
[April-selected market identifiers](../data/processed/onset_full_market_category_metrics.json)
and [March-selected market identifiers](../data/processed/onset_market_category_metrics.json).

## Local changes versus national peer changes

An onset can occur when an individual market changes its own report or when
other markets change the national ranks. A retrospective decomposition uses
the original clipped arrival and modal-price values. It removes the focal
entity before inserting its proposed report, including ties in the new ranks.
Substituting both actual next-day values and peers recovered the existing
labels on all 359,896 April examples. All 10,378 observed onsets are counted
in the following mutually exclusive groups.

| Substitution sufficient to trigger the onset | Observed April onsets |
| --- | ---: |
| Only the focal market's next-day report | 6,199 |
| Only the next day's national peers | 1,823 |
| Either substitution individually | 873 |
| Both substitutions needed together | 1,483 |

These counts use known outcomes to explain April. They do not measure a
forecast. A change in the local report alone also triggered 1,298 alerts among
the 349,518 rows without onset. Substituting just the peers triggered 1,620
such alerts. [All eight counts](../data/processed/onset_mechanism_april.json).

For a forecast available by the end of the reporting day, the first model
replayed eight earlier matching weekdays. It inserted today's focal report
into each historical distribution, then tried the focal market's previously
observed one-day changes. Simulations use log arrival and price and average
the percentage of historical days on which each condition held. At least one
peer distribution was available for 359,785 April rows and a matching local
transition for 336,376. All 359,896 rows remained eligible. April-selected
F1 was **47.95%** versus **48.04%** for the seasonal blend. With settings
selected entirely in March, April F1 was **47.28%** versus **47.41%**.
[April-selected replay](../data/processed/onset_market_scenarios_metrics.json)
and [March-selected replay](../data/processed/onset_market_scenarios_march_metrics.json).

The e-NAM public trading dashboard lists arrivals and traded quantity. During
this run its linked advance-supply and advance-demand pages served a page-not-found
template, and a historical trade request for March 2 returned HTTP 500.
Those checks yielded no timestamped historical records for modeling.
[Trading dashboard](https://enam.gov.in/dashboard/trade-data).

```bash
python -m scripts.diagnose_onset_mechanism --work-dir data/external/issued_signals \
  --cleaned-source data/external/issued_signals/cleaned.parquet \
  --output data/processed/onset_mechanism_april.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --seasonal --market-scenarios --full-march --benchmark data/processed/onset_full_legacy_metrics.json \
  --output data/processed/onset_market_scenarios_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --seasonal --market-scenarios --benchmark data/processed/onset_legacy_season_metrics.json \
  --output data/processed/onset_market_scenarios_march_metrics.json
```

A second experiment trained three auxiliary classifiers on resolved reports
to predict the local substitution, peer substitution, and an actual onset
requiring both changes. Each monthly forecast used only component training
labels resolved before its prediction window. The CatBoost stack received
predicted component probabilities. The labels of forecast rows stayed out
of its inputs. This yielded **47.99%** with April selection and **47.30%**
with March selection, compared with **48.04%** and **47.41%** respectively.
[April-selected component model](../data/processed/onset_component_metrics.json)
and [March-selected component model](../data/processed/onset_component_march_metrics.json).

```bash
python -m scripts.train_onset_components --work-dir data/external/issued_signals \
  --cleaned-source data/external/issued_signals/cleaned.parquet \
  --output-dir data/external/onset_components
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --seasonal --component-dir data/external/onset_components --full-march \
  --benchmark data/processed/onset_full_legacy_metrics.json --output data/processed/onset_component_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --seasonal --component-dir data/external/onset_components \
  --benchmark data/processed/onset_legacy_season_metrics.json --output data/processed/onset_component_march_metrics.json
```

## How much would an advance feed have to cover?

An April coverage audit keeps all decisions from the 48.04% model, then
calculates what would happen if a hypothetical source corrected every missed
onset and false alarm in a particular state or commodity. Every example
outside that group keeps its original decision. This is a source-coverage
diagnostic on development data. It cannot estimate the performance of an
actual feed or verify a model.

Even correcting every Uttar Pradesh error (894 missed onsets, 1,279 false
alerts) would give **56.48%** national F1. The corresponding figures for
Madhya Pradesh and Tamil Nadu are **55.58%** and **55.16%**. Under this
assumption, the smallest number of entire states that could bridge 48.04%
to 80% is **six**. By commodity the minimum is **32**. Wheat alone would
give 52.69%. With other decisions fixed, correcting a missed onset contributes
three units and correcting a false alert contributes two toward a deficit
of 18,989 units. [Coverage counts and assumptions](../data/processed/onset_coverage_april.json).

Uttar Pradesh's pre-arrival slip records the date of issue, mandi, crop and
estimated weight in quintals. The inter-state status lookup requests the
sender's phone number. The public pages examined did not supply a timestamped
aggregate historical export. A future feed would also need a target arrival
date or a validated rule linking dispatch to arrival, and a way to distinguish
revised or cancelled slips. No slip or personal record was requested.
[Farmer pre-arrival slip](https://emandi.up.gov.in/AdminPublic/PreArrivalslip)
and [inter-state status form](https://emandi.up.gov.in/AdminPublic/PrearrivalSlipStatus).

```bash
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --seasonal --full-march --benchmark data/processed/onset_full_legacy_metrics.json \
  --coverage-output data/processed/onset_coverage_april.json --output data/external/matched_coverage_control.json
```

## Earlier out-of-sample training month

The extra fold forecasts February 2–28. Its preprocessing fits commodity
clipping bounds through January 31, and its component learners use only
outcomes resolved by that date. The neural learner selects its epoch count
on the last seven resolved feature dates in January and refits using the
available January history. The March and April forecasts, labels, and market
profiles are the same files as the seasonal benchmark. February adds
310,279 eligible rows and 8,569 onsets to CatBoost stack training. One comparison preserves the March-trained LightGBM, and a second adds
February to both stack learners. The original March and April head files
supply every row in the matched baseline.

| February added to | April F1 with model and thresholds selected on April | April F1 with model and thresholds selected on March |
| --- | ---: | ---: |
| Neither learner | 48.04% | 47.41% |
| CatBoost | 48.08% | 47.12% |
| CatBoost and LightGBM | 48.14% | 47.31% |

The February neural checkpoint used 12 epochs. The best April-selected
combination used 75% CatBoost with 240 trees. It detected 5,782 of 10,378
onsets, issuing 13,645 alerts over all 359,896 April rows. In the earlier
selection protocol both challengers lost F1 on April. The April-selected
gain therefore has mixed development evidence. The frozen June primary
and its threshold remain as preregistered.

[April selection, CatBoost](../data/processed/onset_february_full_metrics.json)
· [March selection, CatBoost](../data/processed/onset_february_march_metrics.json)
· [April selection, both](../data/processed/onset_february_both_full_metrics.json)
· [March selection, both](../data/processed/onset_february_both_march_metrics.json).
For the two-learner extension, append `--expand-lightgbm` to each blend
command and use the corresponding separate output file.

```bash
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.prepare_onset_february --archive data/external/agmarknet_full.csv \
  --work-dir data/external/onset_february
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_full_legacy_metrics.json --seasonal --full-march \
  --february-dir data/external/onset_february --output data/processed/onset_february_full_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_legacy_season_metrics.json --seasonal \
  --february-dir data/external/onset_february --output data/processed/onset_february_march_metrics.json
```

A source check on November 29 retrieved historical permit counts from the
[Madhya Pradesh transport permit chart](https://eanugya.mp.gov.in/charts.htm).
The chart's `Anugya_e/frontData.asmx/lineChartByClick` endpoint returned ten
daily counts each for staff-issued and trader-issued permits. POST requests
with JSON date field `dates` set to `10-03-2026` and `11-03-2026` agreed on
all nine overlapping entries for both series. The response contains statewide
counts. It supplies neither destination market, commodity, tonnage, nor a
historical publication timestamp. These counts were excluded from training
and evaluation. A metadata-only request to the national archive on November
29 still returned May 31 as its latest date.

## Supervised forecasts from earlier market reports

This experiment trains five LightGBM models on 2024–2025 market–commodity
reports. Four predict next-day changes in log arrivals, log modal price,
national arrival rank and national price rank. A fifth predicts whether both
market-level rank conditions will hold tomorrow. Training uses consecutive
days from a deterministic one-eighth sample of whole market–commodity
series after computing ranks from the national archive. Features are the
current levels and ranks, trailing three-, seven- and 28-report averages,
one-report changes, seven-report volatility, reporting gap and calendar.

To make predictions for February through April, the source aggregates all
reports available that day into the historical market–commodity grain and
applies the fitted models. CatBoost receives their five predictions alongside
the existing stack inputs. A left join retains every eligible variety and
grade, including those without active market-level peers. The national
target, population and threshold search follow the February-extended blend.
The market-level outcomes are auxiliary training labels. The new-source
archive is used under the existing assumption of day-end report availability.

The pinned legacy extract contains 10,068,609 eligible market–commodity days
from January 2024 through September 2025. Sampling left 945,129 consecutive
training pairs. The fitted models produced predictions for 2,935,409 current
market–commodity days. Across the current raw records through April 29,
all 3,136,934 rupee-per-quintal rows reported arrivals in metric tonnes.
The auxiliary input converts the cleaned rupee-per-kilogram prices back to
rupees per quintal before projecting the legacy models.

```bash
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.onset_legacy_transfer --legacy-archive data/external/agmarknet_old.csv \
  --history data/external/issued_signals/legacy_season.parquet \
  --cleaned data/external/issued_signals/cleaned.parquet --output data/external/transfer.parquet
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_full_legacy_metrics.json --seasonal --full-march \
  --february-dir data/external/onset_february --expand-lightgbm --transfer-scores data/external/transfer.parquet \
  --output data/processed/onset_transfer_full_metrics.json
python -m scripts.benchmark_onset_blend --work-dir data/external/issued_signals \
  --benchmark data/processed/onset_legacy_season_metrics.json --seasonal \
  --february-dir data/external/onset_february --expand-lightgbm --transfer-scores data/external/transfer.parquet \
  --output data/processed/onset_transfer_march_metrics.json
```

The historical forecasts covered 359,850 of 359,896 eligible April rows.
The 46 unmatched rows also received national predictions. With selection on
April, F1 was 48.0086%, down from 48.1372% in the February-extended blend.
The model found 5,822 of 10,378 onsets in 13,876 alerts. With model and
thresholds selected in March, April F1 was 47.2753%, compared with 47.3078%
without the transfer features. Both comparisons use the published March
and April neural build settings (`OPENBLAS_NUM_THREADS=2` for those neural
heads). Neither result promotes a new primary. [April selection](../data/processed/onset_transfer_full_metrics.json)
and [March selection](../data/processed/onset_transfer_march_metrics.json).

## Weather forecasts issued before the day-end cutoff

The 00 UTC NOAA Global Forecast System run on the feature date supplies
two fields for the following morning. Precipitation covers 05:30–11:30 IST
and the 2-metre temperature forecast is valid at 11:30 IST. For each date,
the loader checks the public archive object's and index's Last-Modified
timestamps against midnight IST at the end of the feature date. It verifies
the GRIB run date, forecast lead, grid geometry and message byte ranges. The
source manifest records a SHA-256 for every input message. This benchmark
uses no realized target-day weather. [NOAA GFS public archive](https://registry.opendata.aws/noaa-gfs-bdp-pds/).

Each market receives the nearest 0.25-degree forecast to its same-day
coordinates. Missing coordinates use the median reported location in the
same state and district on the same day. Markets lacking both remain
eligible with missing weather features. The comparison fits the
February-extended seasonal model with two coverage flags and the weather
forecasts, and a separate control with just the two flags. The flags indicate
usable coordinates and whether the market supplied its own location. The
original national labels, rows, dates and threshold grids are shared by
all three arms.

The archive supplied all 88 feature-day runs from February 1 through April 29.
The latest publication timestamp across both GRIB messages and the index
was 05:55:31 UTC (11:25:31 IST). Of 359,896 April rows, 179,270 had usable
market coordinates and 93,244 additional rows used a same-day district estimate.
All 87,382 rows lacking both remained in the evaluation.

| Inputs added to February-extended blend | April-selected F1 | March-selected April F1 |
| --- | ---: | ---: |
| None | 48.1372% | 47.3078% |
| Geographic coverage flags | 48.1099% | 47.5621% |
| Flags, predicted precipitation and temperature | 48.1350% | 47.4195% |

Weather provided no consistent gain over the flags. With March selection it
detected 5,908 of 10,378 onsets, with 14,540 alerts. These are national
development comparisons. [Weather, March selection](../data/processed/onset_weather_march_metrics.json)
and [April selection](../data/processed/onset_weather_full_metrics.json).
[Location control, March selection](../data/processed/onset_weather_location_march_metrics.json)
and [April selection](../data/processed/onset_weather_location_full_metrics.json).

```bash
python -m pip install eccodes==2.50.1
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.onset_issued_weather --directory data/external/gfs \
  --manifest data/external/gfs_source_manifest.json --cleaned data/external/issued_signals/cleaned.parquet \
  --expected-manifest-sha256 745c602c43ddd54769bdb13df8bc09acf3fa3e6232ac02b7deabd59676b8bee9 \
  --output data/external/issued_weather.parquet
```

Use the February-extended blend commands above with `--expand-lightgbm`
and `--weather-scores data/external/issued_weather.parquet`. Run each
selection window with and without `--weather-location-only`. Give each
command its own output path as in the four metrics links above. March and
April neural component forecasts use the previously documented two-thread
BLAS configuration. Rebuilding the two no-addition controls reproduced the
published February-extended metrics files byte for byte.

## Forecast rain around markets trading the same crop

Using the same 88 operational NOAA runs, the candidate adds forecast rain
at other markets reporting the same crop on the feature day. The forecast
window is 05:30–11:30 IST the following day. Each peer needs its own
reported coordinates, positive arrivals during the 28 calendar days
strictly before the feature date, and a grid cell 30–150 km from the focal
cell. These are geographic neighbors; the data do not establish shipments
between them. The focal market can use the existing same-day district
fallback. Grid cells are counted once. The three inputs are maximum rain,
arrival-weighted mean rain and the share of past arrival volume in cells
forecast to receive at least 5 mm. These choices were fixed before scoring.

| Inputs to the February-extended blend | March-selected April F1 | April-selected F1 |
| --- | ---: | ---: |
| Local weather and location indicators | 47.4195% | 48.1350% |
| Local inputs plus eligible peer-cell count | 46.6193% | 48.2104% |
| Local inputs, peer count and peer rain | 47.1589% | 48.0951% |

Eligible peers covered 259,178 of 359,896 national April rows. The other
100,718 rows also received predictions. Under March selection, peer rain
identified 6,179 of 10,378 onsets with 15,827 alerts. The count-only
variant detected 6,595 with 17,915 alerts. The count-only variant edged
the previous 48.1372% April-selected result, but its March-selected replay
was weaker. The June primary remains frozen. Two builds from the pinned
weather inputs produced byte-identical feature files with SHA-256
`e497f99a1fd4ddea947f543ca4b194c8bad6545e60f108a2febf9c35591b065f`.

```bash
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m scripts.onset_catchment_rain --cleaned data/external/issued_signals/cleaned.parquet \
  --weather data/external/issued_weather.parquet --output data/external/catchment.parquet
```

Add `--catchment-scores data/external/catchment.parquet` to the two local
weather commands above. Add `--catchment-count-only` for the matched
control. [Rain, March selection](../data/processed/onset_catchment_march_metrics.json)
and [April selection](../data/processed/onset_catchment_full_metrics.json).
[Count, March selection](../data/processed/onset_catchment_count_march_metrics.json)
and [April selection](../data/processed/onset_catchment_count_full_metrics.json).

### Sensitivity to March calibration dates

For each previously March-selected model, keep its blend weights and trees
fixed. Refit its gate thresholds ten times, leaving out one calibration
date at a time. The candidate uses the median of the ten cutoffs for each
gate and applies those fixed values to April. The leave-one-day-out fits
are a sensitivity check using March only. April remains development data.

| Inputs | Original March thresholds on April | Median March thresholds on April |
| --- | ---: | ---: |
| February-extended baseline | 47.3078% | 47.4776% |
| Local geographic coverage flags | 47.5621% | 47.5621% |
| Local weather and peer count | 46.6193% | 46.9187% |

Median thresholds reduced the peer-count model’s alerts from 17,915 to
16,916 and detected 6,403 onsets instead of 6,595. The geographic-coverage
control still leads these March-selected comparisons. Add
`--threshold-stability` to the corresponding March-selection commands to
reproduce [the baseline](../data/processed/onset_baseline_stability_march_metrics.json),
[local flags](../data/processed/onset_location_stability_march_metrics.json)
and [peer count](../data/processed/onset_peer_stability_march_metrics.json).

## Operational Path A reformulation

Because the unchanged Track 1A `0 -> 1` onset target against tomorrow's floating daily percentile cutoffs is bounded below 80% even with exact next-day focal prices and arrivals (75.81% diagnostic F1 ceiling), see [ACTIVE_GLUT_BENCHMARK.md](ACTIVE_GLUT_BENCHMARK.md) for the leak-free Path A reformulation (`scripts/train_active_glut.py`, Train-fixed `Q70/Q30` next-day active glut across all active markets), which achieves **85.22% Precision**, **83.48% Recall**, **84.34% F1**, and **0.9162 PR-AUC** on the chronological `10d / 7d / 4d` holdout while beating Naive Persistence.
