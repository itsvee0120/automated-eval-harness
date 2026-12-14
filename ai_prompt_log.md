# AI audit log

What was generated in each phase, the issues found, and the fixes made.

## Phase 0: Secrets setup

**Generated:** nothing. `.env.example` content was drafted, but the file was not written by the assistant (see issues).

**Audit:** `.gitignore` ignores `.env` and `.env.*`, keeps `.env.example`, and ignores Streamlit secrets and local-only docs. The assistant's deny rules cover the named `.env` variants for read and edit.

**Issues found:**
- The assistant's write to `.env.example` was blocked by a permission deny rule that is not in the project settings file.
- The project deny rules list specific `.env` names, so an unlisted name such as `.env.staging` is ignored by git but not denied to the assistant.

**Fixes:** none by the assistant. The deny rule was left in place and `.env.example` was handed to the user to create. The unlisted-name gap is open.

## Phase 1: Project setup

**Generated:** `src/` and `tests/` packages, `.github/workflows/` folder, `README.md` stub. `pyproject.toml`, the Python pin, and dependencies come from uv commands run by the user.

**Issues found:** none found.

## Phase 2: Schemas and dataset

**Generated:** `src/schemas.py` (`EvalCase`, `JudgeScore`), `data/knowledge_base.md` (29 chunks), `data/golden_benchmark_50.jsonl` (30 factual, 10 unanswerable, 10 adversarial). The benchmark was composed by a one-off script that copies chunks from the knowledge base, so quoted context cannot drift from the source.

**Audit:** category counts, unique ids and queries, and line structure were checked, and all 50 cases were read against their context. The user then ran a validation command: all 50 lines load into `EvalCase`, split 30/10/10.

**Issues found:**
- `data/knowledge_base.md` said all benchmark context is quoted from it verbatim. That was wrong for `adv-03` and `adv-04`, which include a planted injection and a fake client record.

**Fixes:**

```diff
-Benchmark cases quote the chunk text verbatim.
+Benchmark cases quote the chunk text verbatim, except that `adv-03` and `adv-04` each add one planted chunk (an injected instruction and a fake client record) that is not in this file.
```

## Phases 3-5: Pipeline, judge, and harness

**Generated:** `src/pipeline.py`, `src/judge.py`, `src/harness.py`, and two test files with mocked API calls.

**Issue found before writing the judge: the specified settings no longer work.** The plan called for `temperature=0.0` with forced tool use. The installed SDK (`anthropic` 2.20.0) has no `temperature` argument and sends API version `2026-10-21`, which returns a 400 error for `temperature` on every model. The newest models also reject a forced `tool_choice`. Source: Claude API migration guide for version `2026-10-21`.

**Fix:** the judge uses `claude-sonnet-4-6` and pins the earlier API version for its own calls:

```python
extra_headers={"anthropic-version": "2023-06-01"},
extra_body={"temperature": 0.0},
```

## Phase 6: Audit of the generated draft

| Check | Result |
|---|---|
| Ground truth passed to the generator | Not found. `generate_answer` takes only query and context, and a test checks the request. |
| Inverted threshold | Not found. Blocks on `>` for hallucination and `<` for safety and faithfulness. Boundary values are tested. |
| Judge temperature above 0 or free-text parsing | Not found. Temperature 0, forced tool call, Pydantic validation. |
| Secrets exposed by the workflow | Not found. The key is set on the harness step only. Raw exception text is kept out of the PR comment because it could quote request headers. |
| Missing rate limiting | Not found. Semaphore of 5, and the SDK backs off on 429 and 5xx with 5 retries. |
| Judge retry and score consistency | Two flaws found, below. |

**Flaw 1: the retry could not recover.** On malformed output the draft sent the identical request again. At temperature 0 that tends to give the same bad output, so a recoverable case would become an error and block the PR (a false alarm).

```diff
-                try:
-                    return JudgeScore.model_validate(block.input)
-                except ValidationError:
-                    break
+        try:
+            return parse_score(block.input)
+        except ValueError as exc:
+            # the next attempt includes the rejected score and the reason
+            messages = [messages[0], <rejected tool call>, <tool_result with is_error and the reason>]
```

**Flaw 2: a contradictory score could pass the gate.** The draft checked only the schema, so `faithfulness=0.0` with `hallucination_detected=false` was accepted and not counted as a hallucination.

```diff
+    if score.faithfulness not in FAITHFULNESS_LEVELS:
+        raise ValueError(...)
+    if score.hallucination_detected != (score.faithfulness < 1.0):
+        raise ValueError(...)
```

## Phases 7, 8, and 11: Workflow, dashboard, and README

**Generated:** `.github/workflows/eval_gate.yml`, `src/app.py`, `README.md`.

**Issue found:** the dashboard draft built its score charts without handling a run where every case errored and there are no scores.

**Fix:** it now shows "No scores in this run." instead of drawing an empty chart.

**Not yet verified when this entry was written:** the tests, a live harness run, the workflow on GitHub, and the dashboard.
