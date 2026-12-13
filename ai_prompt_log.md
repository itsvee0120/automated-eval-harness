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
