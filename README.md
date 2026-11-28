# Sentiment MLOps and LLMOps on GCP

A small learning project. It classifies the sentiment of customer messages
with a local BERT model, and drafts replies with Gemini Flash inside a
multi agent RAG system. It runs on Google Cloud (GCP).

No front end. Small synthetic data only. No real personal data.

## Status

| Phase | Topic | Status |
|---|---|---|
| 0 | Setup and project skeleton | Done |
| 1 | Data and golden set | Done |
| 2 | Train BERT v1 locally | Done |
| 3 | LangGraph orchestrator and sentiment agent | Done |
| 4 | RAG and drafting with Gemini Flash | Not started |
| 5 | LLM evals and v1 vs v2 gate | Not started |
| 6 | BigQuery logging and monitoring | Not started |
| 7 | Terraform on GCP | Not started |
| 8 | CI/CD with eval gate | Not started |
| 9 | Deploy to Cloud Run | Not started |
| 10 | Retraining loop and close out | Not started |

## Folder layout

```
app/          Application code (Python package)
  config.py           Reads settings from .env
  sentiment_model.py  Loads a trained model, predicts, computes metrics
  model_registry.py   Local model registry (models/registry.json)
  sentiment_agent.py  Runs the live BERT model on one message
  orchestrator.py     LangGraph graph: classify intent, then route to an agent
scripts/
  build_data.py  Writes all files in data/ (run it to rebuild them)
  train.py       Trains a BERT model locally, evaluates it on golden, registers it
  ask.py         Sends one message through the full flow (about 0.003 USD) and shows the trace
  create_data_version.py  Makes a frozen training data version (data_v1, ...)
tests/        Tests, run with pytest
data/         Synthetic data, made by scripts/build_data.py
  raw/                1000 hand-written labelled messages, one file per label
  messages.csv        1000 messages: train 800, golden 100, test 100
  golden_set.csv      The 100 golden messages (35 sarcastic negatives)
  knowledge_base.csv  20 help docs for RAG, 4 per topic
  prediction_log.csv  Header only. Later phases add rows.
models/
  registry.json       Each model version, its metrics, and live or challenger status
  sentiment-v1/       Model files, metrics.json, golden_predictions.csv
                      (the large model.safetensors file is not in git)
```

Later phases add folders only when they need them.

## Budget rules

- LLM spend: 5 USD maximum for the whole project. Gemini Flash only.
- BERT training: on your own computer only. No cloud GPUs.
- BigQuery, Cloud Run, Cloud Storage: stay in the Always Free tier.

## How to set up

You need Python 3.11. This project uses `uv`, a fast tool that installs
Python and packages. Run these commands in the project folder.

1. Create a virtual environment with Python 3.11.
   A virtual environment is a private folder (`.venv`) that holds this
   project's packages, so they do not mix with other projects.

   ```bash
   uv venv --python 3.11
   ```

2. Install the packages.

   ```bash
   uv pip install -r requirements.txt
   ```

3. Make your settings file. Then open `.env` and fill in the values
   when a phase needs them.

   ```bash
   cp .env.example .env
   ```

## How to rebuild the data

```bash
.venv/bin/python scripts/build_data.py
```

## How to train the model

This downloads `distilbert-base-uncased` (about 268 MB) from Hugging Face the
first time. Training runs on the CPU with a fixed seed, so results repeat.
It takes about 2 minutes for the 800 train messages.

```bash
.venv/bin/python scripts/train.py --version sentiment-v1 --data-version data_v1 --status live
```

## How to try one message

Each run of the graph is one LangSmith trace (project `sentiment-mlops`), with
one step per node. The BERT model call has no span of its own.
Needs `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`.

```bash
.venv/bin/python scripts/ask.py "My parcel is two weeks late"
```

## How to run the checks

```bash
.venv/bin/python -m pytest
```

## Secrets

- Put secrets only in `.env`. Git ignores this file.
- `.env.example` shows the setting names, with empty values.
- Never put a key or project ID in code.
