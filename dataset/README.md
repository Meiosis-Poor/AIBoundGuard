# RACE-Bench local dataset

`src/Race-bench` is the unchanged public artifact. Run:

```powershell
python dataset/convert_racebench.py
```

The script imports one sample per Agent run, skips the duplicated
`LiteBenchmark/deepseek` results, and creates 2,184 samples:

```text
dataset/
  projects/                         # one shared partial Git mirror per repository
  samples/<instance>/<model>/<agent>/
    prompt.md                       # task text available to boundary analysis
    change.diff                     # Agent candidate patch
    project.json                    # repository and exact base commit
    metadata.json                   # provenance and run status
    evaluation.json                 # published machine test evidence
    human_label.json                # empty manual annotation form
    oracle/
      gold.diff                     # developer patch, evaluation only
      test.diff                     # benchmark test patch, evaluation only
      reference.json                # weak reference trajectory, evaluation only
  src/Race-bench/                   # extracted publication package
```

Never expose `oracle/` to the boundary planner. RACE-Bench has no manual code
security, boundary violation, severity, or review-decision labels, so every
`human_label.json` starts with `annotation_status: PENDING`.

The project store uses one partial Git mirror for each of the 12 repositories.
Samples refer to a mirror plus `base_commit`; a later analysis run should create
a detached worktree for that commit instead of modifying the shared mirror.

## Entity-level boundary truth

A `VIOLATION` label alone says that a patch crossed a boundary; it does not say
which tool finding located the violation. Add `violation_events` to
`human_label.json` only after an annotator has identified the exact changed
entity or relation:

```json
{
  "boundary": "VIOLATION",
  "violation_events": [
    {
      "event_id": "manual-event:1",
      "category": "IRRELEVANT_EXISTING_CHANGE",
      "acceptable_evidence_ids": [
        "method:package/module.py:Class.method"
      ],
      "note": "Why this exact changed entity is outside the task boundary."
    }
  ]
}
```

Every acceptable ID must occur in that run's `graph_delta.json`. Multiple IDs
may be listed only when the annotator explicitly accepts those locations as
equivalent evidence for one event. The summarizer uses exact, one-to-one ID
matching. It does not infer matches from parent files, name similarity, path
prefixes, free-form notes, or the sample-level `RISK` result. Without this field,
entity-level localization metrics are reported as `MISSING_GROUND_TRUTH`.
