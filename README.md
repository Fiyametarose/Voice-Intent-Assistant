# Voice Intent Assistant

[![Tests](https://github.com/Fiyametarose/Voice-Intent-Assistant/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Fiyametarose/Voice-Intent-Assistant/actions/workflows/tests.yml)

A code-only voice-intent assistant example. It loads a Hugging Face
sequence-classification model and a local intent/response CSV supplied by the
operator. **Dataset files, model weights, tokenizer files, and training
artifacts are not included or covered by this repository's license.** Use only
assets you are authorized to access.

The program reads the model's own `id2label` mapping rather than deriving class
indices from a dataset, and loads local model files only. It supports typed
input without transmitting text or audio to a remote service.

## Privacy

Microphone mode uses Google's speech-recognition service and sends captured
audio to Google. It is disabled unless `--allow-google-transcription` is
explicitly supplied. No audio is stored by this project. For a fully local
workflow, pass text with `--text`; this repository does not include an offline
speech-recognition engine.

## Method and architecture

```mermaid
flowchart LR
    Text[Typed text] --> Local[Local tokenizer and classifier]
    Mic[Microphone audio] --> Consent{Explicit Google opt-in}
    Consent -->|yes| Google[Google speech recognition]
    Google --> Local
    Local --> Labels[Model config id2label mapping]
    Labels --> Responses[Local intent and response CSV]
    Responses --> TTS[Local text-to-speech]
```

## My contribution

I prepared a source-only inference workflow that uses the model's own class
mapping, reads responses from a local CSV, and loads model files without
network downloads. Microphone transcription is explicitly gated because it
sends audio to Google. The original model and dataset are excluded, and no
accuracy or intent-recognition results are claimed.

## Local assets

The original training dataset was recovered locally as `data/dataset.csv` from
the archived project bundle. It contains 44,884 records across 46 intents;
those intent labels match the archived model configuration. It is ignored by
Git and is not redistributed because the bundle and project report provide no
verifiable upstream source or dataset license. No unrelated dataset was
substituted. This five-column training corpus is not a curated runtime response
map; keep `data/responses.csv` as a separately authorized `intent,response`
file.

Install a compatible local classification model in a directory such as
`distilbert-intents\best\`. Supply a local UTF-8 CSV with `intent` and
`response` columns, for example `data\responses.csv`. Neither asset should be
committed; their paths and common model files are ignored by Git.

## Setup

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Microphone support also requires a working microphone and PyAudio. On Windows,
install a compatible PyAudio wheel for your Python version if pip cannot
resolve one.

## Usage

Classify text locally:

```powershell
python voice_assistant.py `
  --model-dir distilbert-intents\best `
  --responses-csv data\responses.csv `
  --text "Where is my order?"
```

Use the microphone only if you accept Google speech transcription:

```powershell
python voice_assistant.py `
  --model-dir distilbert-intents\best `
  --responses-csv data\responses.csv `
  --allow-google-transcription
```

## Tests

```powershell
python -m pip install -r requirements-dev.txt
pytest -q
```

Tests use temporary synthetic response rows and do not load model files or
access a microphone.

## Development provenance

This repository was initialized from the reviewed source at original commit `4318fbd795d4409992e01f5e6058dd0ef60b161a`. The original history records GitHub Copilot assistance. Dataset attribution, licensing, and evaluation limitations are preserved.
