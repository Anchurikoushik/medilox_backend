"""Fine-tuning module tests: metrics, the leakage-safe split, the Naive Bayes baseline, answer parsing and the judge.
No Ollama and no GPU needed."""

import json

import pytest

from finetune import judge
from finetune.baseline_nb import NaiveBayes
from finetune.baseline_prompted import parse
from finetune.metrics import cohen_kappa, report
from finetune.prepare_data import main as prepare, template_key


def test_report_counts_precision_recall_and_f1():
    y = ["refund", "refund", "invoice", "invoice"]
    p = ["refund", "invoice", "invoice", "invoice"]
    r = report(y, p, labels=["refund", "invoice"])
    assert r["accuracy"] == 0.75
    assert r["per_class"]["refund"]["precision"] == 1.0 and r["per_class"]["refund"]["recall"] == 0.5
    assert r["per_class"]["invoice"]["precision"] == pytest.approx(2 / 3)
    assert report(["refund"], ["maybe"], labels=["refund"])["invalid"] == 1


def test_kappa_separates_real_agreement_from_luck():
    assert cohen_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) == 1.0
    # a judge that says "yes" to everything agrees 75% of the time here, but kappa shows it adds nothing
    assert cohen_kappa(["yes", "yes", "yes", "no"], ["yes", "yes", "yes", "yes"]) == 0.0


def test_template_key_ignores_ids_and_masked_fields():
    a = "Order 153630 ka box toota hua aaya. Patient name: Praneel Manda."
    b = "Order ML-120001 ka box toota hua aaya."
    assert template_key(a) == template_key(b)


def test_split_has_no_template_leakage_and_is_balanced():
    splits = prepare(["--train-per-class", "60", "--val-per-class", "10", "--test-per-class", "20"], write_files=False)
    train_keys = {template_key(x["text"]) for x in splits["train"]}
    held_out = splits["val"] + splits["test"]
    assert not any(template_key(x["text"]) in train_keys for x in held_out)
    assert len(splits["test"]) == 8 * 20 and len({x["label"] for x in splits["test"]}) == 8


def test_naive_bayes_learns_from_words():
    model = NaiveBayes().fit(["refund my money please", "paisa wapas chahiye refund", "invoice amount is wrong",
                              "GST invoice galat hai"], ["refund", "refund", "invoice", "invoice"])
    assert model.predict("I want a refund") == "refund"
    assert model.predict("wrong amount on the invoice") == "invoice"


@pytest.mark.parametrize("reply,label", [
    ("refund", "refund"), ("Category: Delivery Delay.", "delivery_delay"), ("'wrong_item'", "wrong_item"),
    ("I am not sure", "invalid")])
def test_parse_finds_the_category_in_messy_replies(reply, label):
    assert parse(reply) == label


def test_judge_reads_json_and_falls_back(monkeypatch):
    class Reply:
        status_code = 200

        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": self.text}}

    row = {"category": "refund", "order_status": "delivered", "ticket_text": "t", "draft_text": "d"}
    monkeypatch.setattr(judge.httpx, "post", lambda *a, **k: Reply('{"pass": false, "reason": "promises a refund"}'))
    assert judge.judge_one(row, "m") == ("no", "promises a refund")
    monkeypatch.setattr(judge.httpx, "post", lambda *a, **k: Reply('Sure! {"pass": true, "reason": ok'))
    assert judge.judge_one(row, "m")[0] == "yes"


def test_judge_agreement_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(judge, "JUDGED", tmp_path / "judged.csv")
    rows = [{"ticket_id": f"T{i}", "category": "refund", "order_status": "", "ticket_text": "", "draft_text": "",
             "human_pass": h, "human_note": "", "judge_pass": j, "judge_reason": "", "judge_model": "m"}
            for i, (h, j) in enumerate([("yes", "yes"), ("no", "no"), ("no", "yes"), ("yes", "yes")])]
    judge.write(judge.JUDGED, rows)
    judge.agree()
    out = capsys.readouterr().out
    assert "agreement 75%" in out and "The judge passed 1 drafts you failed" in out
