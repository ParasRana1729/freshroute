# National onset archive preflight

Before scoring, supply the candidate source’s May 25–31 overlap as one CSV
and the frozen June 1–30 append as another. The scorer compares the May
multiset of normalized entity/date, district, coordinates, units, quantities
and all prices against the pinned archive. It checks file hashes and runs
the preflight before building any test outcomes. The June target dates are
June 2–30. The scorer writes the audit beside its combined archive.

Inspect the original source documentation for national reporting coverage,
publication and revision times, grade and variety semantics, and the unit
and native grain of each quantity. Record the evidence in a JSON object with
string fields `source_url`, `national_coverage`, `report_time_and_revisions`,
`grade_and_variety`, `quantity_units`, and `native_arrival_grain`. Include
`extension_sha256` and `overlap_sha256`. The software checks the presence
and file binding of the review. Verification of the documented claims
requires reading the cited source.

The audit reports raw rows, rows retained by the frozen price/quantity
filters, distinct cleaned entity/date keys, duplicate rows, market counts
and invalid values by state and date. It enumerates absent state-days.
Counts below the minimum for that weekday across May 4–31, missing
previously active states, duplicates, and state-days where every multi-entity
group repeats the same quantity are flagged for review. A source-backed
explanation for a legitimate flag can be recorded under its exact message
in the `reviewed_anomalies` object. Confirm that volumes reflect native
entity arrivals and that coverage changes reflect actual reporting. An
unresolved flag blocks scoring. An incompatible unit, invalid value,
missing variety or grade, incomplete date window or May disagreement also
blocks scoring. No check modifies the input or chooses forecast rows.

On the pinned May 25–31 extract, the frozen cleaner retained 132,253 of
135,820 rows and emitted 132,244 distinct entity/date keys. Nine rows
shared a key. Of 5,110 market–crop–days containing multiple distinct
entities, 257 had equal aggregate quantities across them. These known-source
counts explain why an isolated equal quantity warrants contextual review.

To inspect a source before building any labels, run:

```bash
python -m scripts.onset_export_preflight --development agmarknet_full.csv \
  --overlap candidate_may25_31.csv --extension candidate_june.csv \
  --review source_review.json --output export_preflight.json
```

Pass `--overlap-archive candidate_may25_31.csv --source-review source_review.json`
to the frozen score command together with its development and fresh archives.
