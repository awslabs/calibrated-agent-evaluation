# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `calibrated-agent-evaluation run` gates LLM-judge verdicts only when the judge that made them is
  admitted: a CERTIFIED calibration record and a CLEAR bias battery for the same judge version
  under `<root>/records/`, or the full admission chain on a `--judge FILE`. Verdicts from any other
  judge, such as ones brought in with `load` without their records, are refused with
  `JudgeNotAdmittedError` (exit 1). Before, `judge` refused to score with an unadmitted judge, but
  `run` gated whatever judge verdicts were in scope.
- `calibrated-agent-evaluation judge` leaves out a trace (or, for a span judge, a span) that
  already holds a verdict for the judge file's mode from the same judge version
  (`<judge_id>@<fingerprint>`), and says how many it left out; an AgentCore judge's plan says it
  before anything is billed. When nothing is left to score, it sends nothing and writes no
  verdict or run record. A run that records a cassette (`--cassette PATH --cassette-mode record`)
  still judges every target, so the cassette holds a reply for each, and says how many it
  re-judged. Before, a rerun scored and billed every trace again and stored a second verdict when
  the result differed. A changed judge, or another mode, still scores every trace.
- `generate --run --executor agentcore` and simulated multi-turn conversations (`generate
  --multi-turn`, `dataset run`) store the agent's reply as `ingest` does: a reply that is a JSON
  object is stored as that object, and any other reply under `answer`. A conversation also keeps a
  JSON-object reply as JSON, every key with it, in its stored transcript and in the message the
  simulated user answers. Before, they stored `{"text": <reply>}`, so one AgentCore run read by
  `generate --run` and by `ingest --source agentcore` had two output shapes, and a conversation
  joined a JSON-object reply's string values in key order, so its keys were lost. `probe` traces
  still store `{"text": <reply>}`.
- One trace whose output `score --scorer code` or `--scorer sql` cannot run (no code or query in
  it, or code that is not Python) no longer stops the run: the command stores the other verdicts,
  counts the skipped traces in its summary and names each with the reason under `--explain`, and
  exits 1 only when no trace in scope can be scored. The scorers raise the new `ScorerInputError`
  subclass of `ScorerError` for such an output. The billed-call budget and the identity check
  still stop the whole run with nothing stored, and so do a broken oracle and a sandbox that
  cannot run, whose refusal now names the trace it stopped on.
- Ctrl-C stops any command with one line on stderr saying it was interrupted, and exit code 130,
  instead of a Python traceback. `dataset publish` goes on to say what AgentCore may hold at that
  point and that publishing again finishes it; `publish` in the library raises that as
  `Interrupted`, a `KeyboardInterrupt` exported from `calibrated_agent_evaluation.schema.errors`.
  The interactive `probe` setup keeps its own refusal.
- `generate --run --multi-turn --executor strands` prints a plan (the conversations, the most agent
  turns and the most simulated-user model calls) and runs only with `--yes`, as `dataset run` does
  for the same spend; a cassette replay needs neither. Before, it made live model calls with no
  plan and refused `--yes` as a flag of `--executor agentcore` only.
- The `dataset publish` plan for an existing dataset says it creates a new version, with no
  number, and `DatasetPlan.next_version` is gone. The plan named the highest listed version plus
  one, which was wrong once the newest version had been deleted, since AgentCore does not reuse a
  deleted version's number.
- `--rekey-sessions` (on `ingest --source agentcore` and `audit arms`) stores a mixed-session
  trace under its own trace id, with the runtime session its `/invocations` server span names as
  its `session_id`, on both readers and in either span order. A multi-turn conversation is one
  trace per turn in one runtime session, so every turn is stored and the turns group by
  `session_id`; `audit arms` assigns each turn under its own id, counts their session once in its
  arm, and refuses a session whose turns sit in both arms. Before, the trace was stored under the
  session id, so the second and later turns of a conversation were refused as a collision, and
  the Omni reader took the session id that sorted first and the Logs Insights reader the first it
  saw. A mixed-session trace with no such span is refused as ambiguous. A store or an arms read
  made with `--rekey-sessions` before holds those traces under their session ids: ingest the
  window into a fresh store, and an arms read of the same window is refused as changed. From
  Python, `read_arms` no longer takes `rekey_collisions`, and `RawTraceLog.collisions`,
  `KeptTrace.rekey_target` and `KeptTrace.experiment_arns` are gone.
- Labels `ingest --source agentcore --with-scores` stores name the evaluator that gave them as
  their `rater_id` (its ARN), so two evaluators on one trace are two raters. Labels ingested
  before carry no rater, and ingesting their window again into the same store adds a second
  label for each result: re-ingest into a fresh store (a new `--root`, or a new Langfuse project).
- The Langfuse store keeps each trace, span and label in metadata as a string that starts with
  `calibrated-agent-evaluation-json:`, so a whole-number float such as `149.0` reads back as
  written. Langfuse parsed the envelopes the library wrote as JSON and returned such numbers as
  integers, so a trace read from Langfuse gave the failure detector another prompt and cassette
  key, and gave `Evaluate` another request and a dataset slice another digest, than the local copy.
  Envelopes stored before still read, and a label stored before matches the same label written
  now, so retracting it or putting it again acts on that label; a damaged prefixed envelope raises
  `BackendError`. Traces stored before still read such numbers as integers. Langfuse users: put
  those traces again to read them back exactly as the local copy.
- `calibrated-agent-evaluation audit arms` says how many traces it assigned to each arm and how
  many it refused, and exits 1 when it assigned none (the read is still stored, with each trace's
  reason); it printed the number of assignments stored, refused ones included, and exited 0. Its
  count of assigned traces the store does not hold is printed without `--explain` and reads the
  `--backend` store, and an empty or missing store counts every assigned trace; the count was
  printed only under `--explain`, read the local store only, even under `--backend langfuse`, and
  was dropped when that store was empty or missing. Under `--backend langfuse`, a missing
  `[langfuse]` extra or `LANGFUSE_*` key is refused before anything is read from AgentCore. From
  Python, `audit_report.arms_lines` is now `arms_output`, which returns an `AuditLines` marking
  each line as plain or `--explain` only.
- `calibrated-agent-evaluation online read` counts a result whose trace it did not store as one
  whose trace the ingest refused or one whose trace the read never returned, naming the read path,
  the log groups read and `--omni`; it called both "outside this window". A read that returned no
  trace while the config has results for the window exits 1, naming the read path, the groups and
  `--omni`, and a read that read no verdict no longer suggests `online publish`. `online attach`
  records the runtime's own log group on the online record, and `online read` reads the agent's
  spans from it as well as from `aws/spans` (a record written before finds the group by listing
  them, as the ingest does). A recorded group that does not exist is refused
  (`AgentCoreLogGroupMissing`) naming the group, with what to check and `online attach` as the way
  out. `online publish` refuses, naming each read, when the reads recorded name no verdict; it
  gave the reason for verdicts that overlap the calibration.
- `calibrated-agent-evaluation doctor --agentcore` takes `--endpoint` (default `DEFAULT`) and
  passes its runtime check only when the window ingest will read that endpoint: the endpoint's own
  log group exists and is among the groups the ingest finds from the runtime's service name. It
  says where the endpoint's spans land, the group's `spans` stream (unified telemetry) or
  `aws/spans` (split), read with `logs:DescribeLogStreams` on that group, a permission the doctor
  now needs and `infra/agentcore-live-test-role.yaml` grants. It passed when any group existed
  under the runtime's id, for any endpoint.
- `calibrated-agent-evaluation doctor --agentcore` reports an empty CloudWatch Omni domain listing
  as unknown ("no Omni domain listed; Omni reads may still work"). It failed the check, though Omni
  reads name no domain and worked in an account that listed none. That unknown is informational:
  alone it leaves doctor's exit 0, and the summary says it could not decide but needs nothing. Any
  failed check, and any other unknown one, such as a denied call, still exits 1.

### Fixed

- `calibrated-agent-evaluation score --scorer code` and `--scorer sql` read the candidate from the
  replies coding agents give: a bare JSON object carrying `code` (or `sql`), a ```` ```json ````
  block holding one, or the last ```` ```python ```` (or ```` ```sql ````) block, found under the
  output's `code`/`sql` or in the reply under its `answer` or `text` field. Before, only an output
  that was itself `{"code": ...}` or `{"sql": ...}` was read, so traces from `ingest` of a fenced
  or prose reply, and every trace from `generate --run --executor agentcore`, were refused.
- The local sandbox's `SandboxResult.limits_applied` is `False` when any of its CPU-time, memory
  and file-size limits was not applied, and `LocalSubprocessSandbox.limits_not_applied` names the
  missing ones. On macOS, which refuses the memory cap, results said limits were applied while the
  code ran with no memory limit. `score --scorer code` on the local sandbox now says which limit
  the code ran without.
- The code scorer scores a correct solution that leaves a process running, such as a
  `subprocess.Popen(["sleep", "30"])`, on its tests, and ends that process when its tests finish.
  Before, it waited for the process to let go of the test runner's output, scored the solution
  FAIL as timed out, and left the process running after scoring. A process the scored code moves
  into a session of its own is still not ended.
- The code scorer raises `ScorerError`, naming the cause, when the sandbox cannot start the
  process that runs the candidate's tests, and stores no verdict. Before, it scored the trace FAIL
  with a critique that blamed the candidate, which never ran.
- The plan of `probe --executor agentcore --policy-cases` says the Policy decision read lasts
  "about N s (300 s plus 10 s per trial), plus one confirming read". It said "at most N s", but a
  read under way at that point finishes and a trial whose last read matched is read once more, so
  the read can end past it.
- `calibrated-agent-evaluation probe --executor agentcore`, and `--policy-cases` through it, stops
  each session only once the run's root span is in the log store: after the reply it reads the
  run's trace from `aws/spans` and the endpoint's own log group with `logs:FilterLogEvents`
  (unbilled) every 5 seconds for about 60, then stops the session. At that deadline, or when the
  log store can't be read, it stops the session anyway, records why the run's spans may be
  incomplete on its run record (the new `spans_incomplete` field; earlier manifests still load),
  and the summary counts those runs. It stopped each session as soon as the reply was read, which
  ended the runtime before it sent the run's last spans, so AWS kept traces without their root
  span. `RuntimeProbeAdapter` takes `span_wait_seconds` and `span_poll_seconds`. A wait
  interrupted (Ctrl-C) still stops the session and records that its spans may be incomplete, and
  each read of the wait covers only the run's own minutes.
- A judge built from an AgentCore evaluator whose rating scale is categorical or
  multi-dimensional, or from a derived evaluator whose base's scale is, is refused with
  `AgentCoreRatingScaleUnsupported` before any billed call, and `classify_evaluator` classes such
  an evaluator advisory-only. Before, the judge read only a numerical scale, stored FAIL for every
  verdict whose label was not in a fixed list of pass words (such as "Good"), and was still
  classed calibratable. Read with no judge (`ingest --with-scores`, `read_scores`), a result with
  a label and no value is refused with `AgentCoreScoreCategorical`; the ingest skips and counts
  it rather than storing a FAIL.
- An AgentCore judge run that an `Evaluate` call fails part way, on a network error, a service
  error or throttling, now names how many billed calls had returned verdicts before it and their
  cost, and says nothing from the run was stored, so running it again bills them again. It says
  the call failed before any verdict was produced only when no call was billed; on a network or
  service error it said so whatever had been billed.
- `dataset publish` reports a slice unchanged since its version, and writes nothing, only while
  that version is the dataset's newest and the dataset's draft still matches it, read from the
  `ListDatasets` summary's draft status and example count. When the draft no longer matches, the
  plan says it refills the draft, and `--yes` replaces the draft with the slice and creates no
  version (`DatasetPlan.refills_draft`). A slice that records an older version, or one since
  deleted, is published as a new version, and the plan says the newest version differs from the
  one the slice records (`DatasetPlan.differing_newest`). Before, a slice whose examples matched
  the version it recorded was reported unchanged whatever the draft held and however old that
  version was, so a publish that stopped after clearing the draft left it empty, and every later
  publish said the slice was unchanged and left the draft empty.
- `dataset publish` of a slice that records no version of the dataset its `--name` names, or an
  older one, reads that dataset's newest version, and when it holds the slice's examples in any
  order, records it in the slice file and writes nothing to AgentCore
  (`DatasetPlan.existing_version`). A publish stopped after AgentCore created the version, before
  the slice file recorded it, was refused on every later publish as a name conflict that said the
  slice "was not published to it", or, for a slice that recorded an older version, made the next
  publish create another version of the same examples. A slice that records no version, whose
  newest version holds other examples, is still refused, naming that version.
- `dataset answers` and `dataset build` take `--frame`, as `score` does, and read only that
  frame's traces; the build summary and the nothing-to-build refusal name the frame, and a
  `--trace ID` in another frame is refused naming that frame, with a suggestion to drop `--frame`
  or pass the trace's own. They read every labeled trace in the store, so a slice built from a
  shared store held scenarios from traces the user did not mean to publish, and `--frame` was
  refused as an unknown argument.
- `dump` and `load` say in their help that they copy the local store only, and refuse
  `--backend langfuse` (exit 2) before the store is opened, saying the Langfuse store can't list
  everything it holds and what to do instead. Before, their help offered the Langfuse backend and
  the refusal came after it was opened. A judges-only dump and its load take either backend.
- `calibrated-agent-evaluation dump` and `load` carry the AgentCore Runtime executor's run
  manifest under `<root>/records/agentcore`, so a replay root moved with them keeps the run
  provenance `audit retest` checks. A reloaded executor replay root had none, and the re-test
  refused every trace in it.
- `calibrated-agent-evaluation ingest --from-langfuse` copies each ingested trace's labels into the
  store beside it, skipping any label the store already holds, and its summary counts them. It
  brought the traces only, so `audit retest` and `improve --evaluate` on roots filled from Langfuse
  refused for want of verdicts that were in Langfuse. A dry run copies no label.
- `ingest --source agentcore` without `--omni`, and `audit arms`, read a runtime's spans from the
  `spans` stream of its own log group as well as from `aws/spans`, and merge them. On unified
  telemetry, the default for agents created since July 2026, the spans are only in the runtime's
  own group, and the ingest reported `0 ingested` with exit 0 over windows with traffic. The
  runtime's groups are found from `--runtime` with `logs:DescribeLogGroups`, which these reads and
  `--omni`'s trace count now need, and a `--runtime` that is not the runtime's `service.name`
  (`<agent name>.<endpoint>`) is refused before any call (`AgentCoreLogGroupUnresolved`). A
  runtime deleted and created again under the same name leaves its old group behind, so every
  group of that name and endpoint is read and named on a `[read]` line; with none, `aws/spans` is
  read alone and a `[read]` line says no group was found. A window that holds no trace names the
  groups it read.
- The live-test role in `infra/agentcore-live-test-role.yaml` can read the batch-evaluation result
  groups (`/aws/bedrock-agentcore/evaluations/batch-evaluations/results/*`), which
  `ingest --with-scores` reads through Logs Insights; the read was denied. Its descriptions no
  longer say `aws/spans` holds every runtime's spans, which is false under unified telemetry.
- An AgentCore window read through `--omni` checks its traces against the ones Logs Insights
  holds for the same runtime and window, and is refused (`AgentCoreCountShortfall`, an
  `AgentCorePartialResult`) naming the missing traces when Omni returned fewer. Over a period
  Omni's copy of the account's telemetry did not cover, `--omni` returned 13 of 18 traces with no
  warning. On a young window, whose Omni copy can trail the log groups, a short read is taken as
  not settled and read again: only a final read is refused, and a trace still missing when the
  re-reads stop is named as not stored. The count is one more Logs Insights scan over the
  runtime's groups, so `--omni` now needs `logs:StartQuery` and `logs:GetQueryResults` too; when
  those calls fail, as for a role granted Omni alone, the refusal says it is `--omni`'s
  trace-count cross-check and names the permissions it needs.
- `ingest --source agentcore --with-scores` stores a result that names a session and no trace on
  the one trace of that session the ingest stored. When it stored several turns of the session,
  the result scored the whole conversation, so it is stored on no turn and the `[scores]` line
  counts it as unaddressable. Before, such a result was stored only on a trace keyed by its
  session id, and dropped otherwise.
- `ingest --source agentcore --with-scores` reads evaluator results up to `--until` plus
  `CALIBRATED_AGENT_EVALUATION_AGENTCORE_SCORE_WAIT_SECONDS` (1,200 by default), never past now,
  and prints how many labels it stored, already held, dropped and failed, and until when late
  results can still land. Results that landed after `--until` were skipped with nothing reported.
- A young AgentCore window (read less than 300 s after it ended, with a lowered settle lag) is
  read again, with waits that double from 10 s to a minute, until two reads agree and every trace
  is whole. The re-reads stop 300 s after the window ended, or 5 minutes after the first read, and
  the last read is then final: the whole traces are stored, each incomplete one is named and not
  stored, and a `[young window]` line says when to ingest the window again. Before, such a window
  was read once, so a read moments after it ended could store nothing and report `0 ingested`
  with exit 0 while the traces existed.
- An AgentCore window read places a trace in the window its root span ended in, and reads back
  before `--since` by `CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_RUN_SECONDS` (900 by default), so
  a run that started before `--since` is stored whole, and a run whose root ends at or after
  `--until` is the next window's, on both readers. A trace that started before the read began, or
  whose root span was not read, is named and not stored. Before, the readers selected each span by
  when it ended, so a window whose `--since` fell inside a run stored the run as complete without
  the tool spans that ended before `--since`, and Logs Insights and Omni bounded `--until`
  differently, so a record at `--until` could be in one reader's result and not the other's.
- The per-run span reader (`AgentCoreSpanReader`, which `generate --run` and `dataset run` use)
  reads a run's spans and content from `aws/spans` and from the runtime's own log group for the
  endpoint invoked, on both its index read and its log-store check, and merges them. Every run on
  a unified runtime failed after its billed invocation and the 300 s wait, and a run that called a
  Gateway on one failed with no agent tree, since only the Gateway's spans were in `aws/spans`. It
  refuses a `runtime_arn` that is not a runtime ARN, and a run whose endpoint has no log group by
  the read's deadline with `AgentCoreLogGroupMissing`, naming the qualifier, the group and how to
  list the runtime's endpoints. A run with no spans is refused naming the groups read and unified
  telemetry as a cause.
- `calibrated-agent-evaluation ingest --source agentcore` records each trace it refused or skipped
  under `<root>/records/agentcore-refused`, which `dump` and `load` carry, and `audit retest`
  refuses a `--development-root` that still lacks one of them, naming it. The held-out check took
  the stored traces as the whole development set, so a development trace the ingest refused (one
  cut off at the window's end, say) could be a confirmation question and the change still be
  accepted.
- The `audit retest --verdicts judge` refusal of a judge with no calibration or bias record names
  the record root it searched (`--root`) and gives both ways out as commands to paste: load the
  judge's records from the root that certified it (`dump --judges-only`, then `load`), or run
  `calibrate` (or `bias`) with `--root` and the flags the step takes. It named only the replay
  store the verdict was in and said to run `calibrated-agent-evaluation calibrate`, which read the
  default root and needs new gold labels.
- The plain output of `audit abtest` carries what qualifies its claim: that it is provisional,
  with AgentCore's analysis time, that its arms are an A/A comparison, or that AgentCore reported
  no results. `audit recommendation` says when it has no result bundle version and names its
  error code, and `audit retest` prints the audit and improve record ids it stored. Each of these
  printed only under `--explain`, and `--explain` printed the plain lines twice; it now adds only
  the other lines.
- `calibrated-agent-evaluation audit report` warns when an arm's AgentCore `sampleSize` is above
  the runtime sessions the arms read counted, and notes another stored A/B test whose claim names
  the same online evaluation configuration. An A/A test run on a Gateway and configuration an
  earlier test used was reported with the earlier test's figures, and nothing pointed it out.
- `calibrated-agent-evaluation audit retest` refuses, before it stores anything, an arms read that
  assigned no trace to either arm, naming the read and how many traces it refused. It re-tested on
  such a read and stored an audit record whose arms side was empty, and the slice it decided could
  not be re-tested with a corrected read.
- `calibrated-agent-evaluation audit arms` over a window whose read returned no trace at all says
  so, naming the runtime, the window, the read path and the log groups read, and suggests
  `--omni` or another window; after an `--omni` read, whose Logs Insights count found none too, it
  says both read paths found none and suggests another window. It blamed the agent's build,
  saying only agents on `BedrockAgentCoreApp` carry the arm stamps, which it still says when
  traces came back unstamped.
- `calibrated-agent-evaluation doctor --agentcore --runtime` takes the runtime's id or its ARN as
  well as its name; given either, it reported that no runtime had that name. An ARN is matched
  whole, and one of another region than `--region` is refused saying to pass its region.
- `calibrated-agent-evaluation doctor --agentcore --region` with a region the account has not
  enabled, such as an opt-in one, fails the region check saying the region isn't enabled: when STS
  there refuses the credentials as an invalid token, the doctor asks the global STS endpoint, and
  only credentials both refuse are reported as the credentials' fault. It said no AWS credentials
  were found. STS deactivated in the region (`RegionDisabledException`) fails the region check
  saying so, and the other checks still run; any other STS failure, such as throttling, is
  reported as it is.
- The failure detector refuses, with `SessionConversionError`, a trace with two spans under one
  span id, which pointed a failure in either at the same span, and a span payload holding NaN or
  an infinity, which reached the model as text that is not JSON. `detector_bedrock_model` refuses
  a `region` that is not a lower-case region name with `DetectorConfigError` when it builds the
  model; an empty one used the default region and the others failed only at the first call.
- The failure detector and the draft namer refuse an answer the model stopped at its output limit
  with the new `DetectorOutputCutOff`, a `DetectorOutputError`, whose message says it was cut off
  and to raise the limit. Before, the cut-off answer was reported as unreadable, with advice to ask
  again that hit the same limit. `detector_bedrock_model` takes `max_tokens=` to set the limit.
- The failure detector reports a model error as a trace too large (`DetectorSessionTooLarge`) only
  when the message is about the size of the input, Bedrock's own input-size messages included. An
  error that only mentions `max_tokens`, or says something else is "too long", such as a
  `max_tokens` setting above the model's maximum, is a `DetectorCallError`. A detector library
  that asks for a model call other than the one it was checked to make, as after a release that
  builds its prompt differently, raises the new `DetectorLibraryMismatch`, naming the installed
  and the checked `strands-agents-evals` and the vendor surface check, where it raised
  `DetectorSessionTooLarge` with advice to detect a smaller trace.
- The draft namer refuses a prompt over the detector library's own size estimate before any call,
  and maps a model's refusal of its prompt as over its input limit to the same error, the new
  `DraftNamingTooLarge`, which names the cluster count and `max_critiques_per_cluster`. Before, it
  checked nothing before the billed call, and the overflow was a generic `DetectorCallError`.
- A cassette keeps one answer per prompt and model: recording a prompt with a second model keeps
  the first model's answer beside it, and each model replays its own. Before, the second recording
  replaced the first, a paid answer lost. Recording again with the same model replaces its answer
  as before, and existing cassettes read and replay unchanged.
- When the failure detector or the draft namer refuses a model answer that a cassette holds, the
  refusal says the answer is cached in that cassette, which replays it in auto and replay mode,
  and to ask again in record mode. Before, it advised detecting the trace or naming the clusters
  again, which in auto mode replayed the same answer with no model call.
- A model config holding a value that is not JSON, such as an object, a NaN or an infinity, is
  refused with `DetectorConfigError` when the failure detector or the draft namer is built, and
  with `CassetteError` before the call when any cassette stamps it. Before, the value was recorded
  as its text, which for an object holds a memory address, so the recording never replayed in
  another process.
- A refusal of the CLI's own (`CliError`) no longer prints its class name under `--explain` or
  `CALIBRATED_AGENT_EVALUATION_EXPLAIN=1`: the message is printed as it is, followed by the type of
  the error it wraps, such as `(from AgentCoreError)`. It read `CliError: ...`.

## [0.1.0] - 2026-11-24

The first public release.

### Added

- A Python library and the `calibrated-agent-evaluation` CLI that take agent traces through one
  pipeline: probe, define, generate, label, cluster, calibrate, bias, judge, run and improve.
- Trace ingestion from OpenTelemetry (OTLP JSON and protobuf, with the OpenInference and
  OpenLLMetry conventions), Inspect AI logs, Strands agents, Langfuse, JSONL and Parquet datasets,
  into a local SQLite/CSV store or an optional Langfuse backend.
- Judge calibration against human gold labels. A judge is certified only when the 95% lower bounds
  on its true-positive and true-negative rates clear the gate, and each gold set is used once.
- Failure rates corrected for judge error (Rogan–Gladen) with an interval, a CI gate on each
  failure mode's pass-rate lower bound, input-drift reports and multiple-comparison correction.
- A CALM bias battery for judges, Good–Turing saturation checks, failure-mode clustering and
  sample-size planners.
- Before-and-after evaluation of a fix against a pre-registered target, with McNemar tests and a
  Holm-corrected guard panel.
- A FastHTML review UI for human labeling, an inter-rater agreement gate, and pairwise preference
  ranking for subjective qualities that never gates.
- An opt-in Amazon Bedrock AgentCore plug-in: account checks, trace ingest, a Runtime executor,
  evaluator judges, online evaluation, dataset publishing and A/B test audits.
- A Claude Code skills plugin with five skills that drive the CLI.
- `calibrated-agent-evaluation quickstart`, which runs a bundled sample corpus end to end, offline
  and with no keys.

[0.1.0]: https://github.com/awslabs/calibrated-agent-evaluation/releases/tag/v0.1.0
