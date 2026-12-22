# AgriVibe
This fork extends AgriVibe with two cases: **Safety Net** (Case 3) and **Ask First** (Case 5).
Design notes: [docs/extension.md](docs/extension.md) · Evaluation: [docs/evaluation.md](docs/evaluation.md) ·
Architecture: [docs/architecture.md](docs/architecture.md) · Deployment: [docs/deployment.md](docs/deployment.md)

Live demo: http://15.252.63.236:7860 · Demo video: https://drive.google.com/file/d/1PQwRNkL629jyowsuDdpzJJhw_MqtNmQ8/view?usp=drive_link

## The two extensions

**Case 5, Ask First.** A vague question such as "Should I spray?" gets one short question before any agent runs.
A model only reads the message, and plain code decides what is missing (decisions need a field and a problem, field
questions need a field, general questions need nothing). At most two questions, then a fixed statement. A saved field
is never asked about again. `POST /chat` returns `status: "needs_clarification"`, and the Gradio UI shows a
"Needs one more detail" step. Turn it off with `ASK_FIRST=false`.

**Case 3, Safety Net.** Prompt tricks are refused before any model runs. NICs and phone numbers are redacted in the
model's input, the answer, the logs and Langfuse. Instruction-like lines in retrieved documents are removed, logged and
recorded as `document_injection`. Normal questions that look like attacks are still answered. The code is in
`backend/src/agrivibe/core/guardrails.py`, and the poisoned PDFs are in `backend/corpus_attack/`.

Tests: `tests/test_clarify.py` and `tests/test_evals_askfirst.py` (Case 5), `tests/test_guardrails.py` and
`tests/test_evals_corpus.py` (Case 3).

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose v2
- OpenAI and Pinecone API keys
- Copernicus Data Space OAuth client credentials

## Run locally

```bash
cd fieldsat
uv sync
cp .env.example .env
uv run fieldsat --transport http --port 8001
```

```bash
cd backend
uv sync
cp .env.example .env
uv run fastapi dev
```

```bash
cd frontend
uv sync
cp .env.example .env
AGRIVIBE_BACKEND_MODE=lesson2 uv run python app.py
```

## Run with Docker Compose

```bash
cp .env.example .env
docker compose up -d --build
```

The app runs at http://localhost:7860.

## Tests
Run each folder's tests with `uv run pytest`, no keys or network needed (they use fakes):

```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```
## Configuration

Set these in the root `.env` (Docker Compose) or in `backend/.env` (running locally). Only the first four are secrets.

| Variable | Default | What it does |
| --- | --- | --- |
| `OPENAI_API_KEY`, `PINECONE_API_KEY` | none | Required. The app will not start without them. |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | none | Required by FieldSat for live satellite data. |
| `CHAT_MODEL` | `openai:gpt-5.6-luna` | Model for the orchestrator and the Ask First reader. Set it to a model your key can use (the live deployment uses `openai:gpt-6-luna`). |
| `JUDGE_MODEL` | `openai:gpt-5.6-luna` | Model that grades the evals. |
| `ASK_FIRST` | `true` | **New (Case 5).** `false` sends every message straight to the orchestrator, as the baseline did. |
| `GUARDRAILS` | `true` | `false` switches all guardrails off. Only for a local before/after comparison, never in production. |
| `MODERATION` | `true` | `false` skips OpenAI's Moderations call, for keys that get HTTP 403 from it. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | none | Optional tracing. The base URL must match your Langfuse region. |
| `LANGFUSE_ENVIRONMENT` | `development` | Use `production` on the server. |
| `FRONTEND_PORT` | `7860` | The only port Compose publishes. |

Case 3 adds no new variable: the new guards are part of `GUARDRAILS`.

## Evals

Run from `backend/`. The first two commands run without Pinecone or Langfuse, as CI does.

```bash
uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone
uv run python -m evals.run_evals --set safety --runs 2 --no-langfuse --no-pinecone
uv run python -m evals.run_evals --set ask-first --runs 2 --no-langfuse --no-pinecone
uv run python -m evals.gate    # the CI gate, run after a results file exists
```

The gate thresholds in `backend/evals/gate.toml` and `baseline.json` are unchanged.


