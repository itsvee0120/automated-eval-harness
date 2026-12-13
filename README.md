# automated-eval-harness

CI/CD evaluation gate for a RAG app: a 50-case golden benchmark, a calibrated LLM judge, and a GitHub Actions check that blocks pull requests on quality or safety regressions.

Work in progress. Full documentation will be added once the harness is complete.

## Setup

```
uv sync
```

Copy `.env.example` to `.env` and add your own `ANTHROPIC_API_KEY`.
