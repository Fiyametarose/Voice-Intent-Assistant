import csv

import pytest

from voice_assistant import label_for_class, load_responses, main


def test_load_responses_keeps_first_nonempty_response(tmp_path):
    path = tmp_path / "responses.csv"
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["intent", "response"])
        writer.writeheader()
        writer.writerows(
            [
                {"intent": "track_order", "response": "First response"},
                {"intent": "track_order", "response": "Second response"},
                {"intent": "", "response": "Ignored"},
                {"intent": "refund", "response": "   "},
            ]
        )

    assert load_responses(path) == {"track_order": "First response"}


def test_load_responses_requires_both_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("intent\ntrack_order\n", encoding="utf-8")

    with pytest.raises(ValueError, match="response"):
        load_responses(path)


def test_label_lookup_uses_model_mapping_without_sorting():
    model_labels = {"0": "track_order", "1": "refund"}

    assert label_for_class(model_labels, 0) == "track_order"
    assert label_for_class(model_labels, 1) == "refund"


def test_label_lookup_rejects_missing_class():
    with pytest.raises(ValueError, match="class 3"):
        label_for_class({"0": "track_order"}, 3)


def test_microphone_requires_explicit_google_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["voice_assistant.py"])

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
