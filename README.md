# AgentLab

Independent evaluation platform for AI agents.

## Project Overview

AgentLab captures and replays agent execution traces, attributes failures, compares runs, and applies evaluation gates. It is a standalone evaluation application with its own evaluation package, persistence layer, API, and dashboard.

## Core Features

- Trace and evaluation-case persistence (failure attribution and assertion results
  are written back to each trace, so the replay view matches evaluation reports).
- Trace replay: reconstruct an offline tool environment from recorded tool responses
  and re-drive the harness to verify a run's execution path is reproducible.
- Failure attribution across eight categories.
- Run comparison across versions.
- Configurable pass/fail gates and regression checks.
- Optional LLM judge and API-backed evaluation.
- Pluggable persistence: JSON file, normalized SQLite (`sqlite:///...`), or
  PostgreSQL (`postgresql://...`) via `AGENTLAB_DB_DSN`.
- Optional API Key authentication (`AGENTLAB_API_KEY`) on all API routes.
- Real-usage cost reporting with configurable pricing (`AGENTLAB_PRICING_JSON`).
- Local dashboard and seeded demonstration workflow.

## Tech Stack

Python, FastAPI, SQLite, Pydantic, pytest, and a browser dashboard. The `agent_core` package provides generic runtime and tracing integrations; evaluation logic resides in `agentlab/`.

## System Architecture

The `agentlab` package contains evaluation models, harness, failure attribution, comparison, gates, persistence, API, and dashboard. `agent_core` supplies generic runtime and tracing adapters. The API stores evaluations locally and serves the dashboard.

## Project Structure

```text
agentlab/       Evaluation domain, harness, API, persistence, dashboard
agent_core/     Generic runtime, LLM, MCP, and tracing adapters
tests/          Unit, API, evaluation, comparison, and regression tests
docs/           Architecture, API, and database schema
requirements.txt
```

## Installation

Use Python 3.11 or newer:

```sh
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
```

## Configuration

Local evaluation can use the included demonstration setup. Optional model integrations use environment variables such as `LLM_API_KEY` and `LLM_BASE_URL`; provide them in an ignored local `.env` file or process environment. Never commit credentials.

## Quick Start

Run tests and start the local dashboard/API:

```sh
python -m pytest -q
python -m uvicorn agentlab.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. See the API and architecture documentation for seeded evaluation behavior and alternate launch options.

## API Documentation

Routes and schemas are documented in [`docs/api.md`](docs/api.md). The database model is in [`docs/db-schema.md`](docs/db-schema.md), and architecture in [`docs/architecture.md`](docs/architecture.md). The interactive OpenAPI page is available at `/docs` when running locally.

## Testing

Run `python -m pytest -q`. The existing suite covers core evaluation, failure attribution, replay, comparison gates, persistence, and API behavior.

## Limitations

Evaluation scores depend on the configured cases and criteria. LLM judge results can vary and require provider credentials. Tests establish software behavior, not general validity of agent quality rankings. The local service should not be exposed publicly without deployment security review.
