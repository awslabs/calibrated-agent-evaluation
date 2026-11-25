# AgentCore judge fixtures

One file here is read by the tests; the other three are kept as a recorded reference.

- `goal-success-evaluator.json`: the live `GetEvaluator` document for `Builtin.GoalSuccessRate`,
  read on 2026-11-05. `tests/test_agentcore_session_judge.py` and `tests/test_cli_dataset_run.py`
  read it to build the session judge from the evaluator's live level and rating scale. The
  built-in's ARN carries no account, and the document holds no account, runtime or caller id, so
  it is committed as returned.

The other three are written offline by `scripts/record_agentcore_evaluate.py`, with no AWS call.
No test or command reads them; they record the shapes and live values of a `Builtin.Correctness`
judge run, and the script rewrites them from the current serializer:

- `get_evaluator.json`: a `GetEvaluator` document for `Builtin.Correctness`.
- `evaluate.json`: for ORD-1002 and CLM-4471, the `Evaluate` request the serializer builds and the
  response.
- `price_list.json`: the Price List `GetProducts` request for us-east-1 and its entries.

These three are synthetic recordings of live values. Each trace's value and label, the
evaluator's type, level and rating scale, and the Price List rates were recorded live on
2026-11-03 in an AWS test account; each explanation is abridged from the live run's. The
evaluator's instructions, rung definitions, model id and timestamps are placeholders. No live
response is committed, so the files hold no account, runtime or caller id; the recorder refuses
to write one.

## Names rewritten after recording

The names in these recordings that carried the project's earlier working name (resource names,
session ids, span attribute keys and scope names) were rewritten in place by
`scripts/rewrite_recordings.py`; see "Names rewritten after recording" in `fixtures/README.md`.
Nothing else in them changed.
