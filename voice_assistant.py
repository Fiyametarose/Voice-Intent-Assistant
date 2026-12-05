"""Run a local intent classifier with optional speech input and text-to-speech."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

UNKNOWN_RESPONSE = "I'm not sure I understood. Can you repeat?"
UNMAPPED_RESPONSE = "I recognized the intent, but no response is configured."


def load_responses(csv_path: Path) -> dict[str, str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Response CSV not found: {csv_path}")

    responses: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"intent", "response"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Response CSV is missing columns: {', '.join(sorted(missing))}"
            )

        for row in reader:
            intent = (row.get("intent") or "").strip()
            response = (row.get("response") or "").strip()
            if intent and response:
                responses.setdefault(intent, response)

    if not responses:
        raise ValueError("Response CSV contains no non-empty intent/response pairs.")
    return responses


def label_for_class(id_to_label: Mapping[Any, str], class_id: int) -> str:
    label = id_to_label.get(class_id)
    if label is None:
        label = id_to_label.get(str(class_id))
    if not isinstance(label, str):
        raise ValueError(f"Model configuration has no label for class {class_id}.")
    return label


def predict_text_with_response(
    text: str,
    model: Any,
    tokenizer: Any,
    responses: Mapping[str, str],
    device: Any,
    confidence_threshold: float = 0.4,
) -> tuple[str, str]:
    if not text.strip():
        raise ValueError("Input text must not be empty.")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    import torch

    model_inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
    )
    model_inputs = {
        name: tensor.to(device) for name, tensor in model_inputs.items()
    }

    with torch.inference_mode():
        logits = model(**model_inputs).logits
        probabilities = torch.softmax(logits, dim=-1)
        class_id = int(torch.argmax(probabilities, dim=-1).item())
        confidence = float(probabilities[0, class_id].item())

    id_to_label = getattr(model.config, "id2label", None)
    if not isinstance(id_to_label, Mapping):
        raise ValueError("Model configuration does not provide an id2label mapping.")
    intent = label_for_class(id_to_label, class_id)
    if confidence < confidence_threshold:
        return "unknown", UNKNOWN_RESPONSE
    return intent, responses.get(intent, UNMAPPED_RESPONSE)


def load_local_model(model_dir: Path) -> tuple[Any, Any, Any]:
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Local model directory not found: {model_dir}. "
            "Model files are not included in this repository."
        )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


def transcribe_once() -> str:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source, timeout=5, phrase_time_limit=20)
    return recognizer.recognize_google(audio)


def speak(text: str) -> None:
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.say(text)
    engine.runAndWait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("distilbert-intents/best"),
        help="Path to a locally supplied Hugging Face sequence-classification model.",
    )
    parser.add_argument(
        "--responses-csv",
        type=Path,
        default=Path("data/responses.csv"),
        help="Local CSV with intent and response columns.",
    )
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument(
        "--text",
        help="Classify text directly instead of capturing audio.",
    )
    parser.add_argument(
        "--allow-google-transcription",
        action="store_true",
        help="Explicitly allow captured audio to be sent to Google's speech service.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if args.text is None and not args.allow_google_transcription:
        parser.error(
            "Microphone mode sends audio to Google's speech service. "
            "Use --allow-google-transcription to opt in, or pass --text."
        )

    model, tokenizer, device = load_local_model(args.model_dir)
    responses = load_responses(args.responses_csv)
    text = args.text if args.text is not None else transcribe_once()
    intent, response = predict_text_with_response(
        text,
        model,
        tokenizer,
        responses,
        device,
        confidence_threshold=args.threshold,
    )
    print(f"Intent: {intent}")
    print(f"Response: {response}")
    speak(response)


if __name__ == "__main__":
    main()
