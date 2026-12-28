# Changes: fine-tuning and model choice

Purely additive: a new `finetune/` folder and one test file. No existing code changes, and nothing new to install on the laptops. The fine-tuning itself runs on Google Colab's free GPU, which installs its own packages.

## 1. Add the files

Unzip `finetune_addon.zip` and copy into the backend folder:

```
medilogix-backend/
  finetune/
    __init__.py
    metrics.py              precision, recall, F1, confusion matrix, Cohen's kappa (plain Python)
    prepare_data.py         train/val/test files from the tickets, split without leakage
    baseline_nb.py          Naive Bayes classifier in plain Python
    baseline_prompted.py    the local LLM classifying with a prompt (zero-shot or few-shot)
    compare.py              every run side by side
    colab_lora.ipynb        LoRA fine-tuning on Colab's free GPU
    judge.py                LLM-as-judge for reply drafts, with agreement against human ratings
  tests/
    test_finetune.py        (new)
```

## 2. Check it works

1. `pytest`: all tests should pass (96 if you have every module so far).
2. Prepare the data (Postgres running):
   ```
   python -m finetune.prepare_data
   ```
   It prints the two traps it avoids: all 24 ticket subjects give the category away, and with a random split 93% of test tickets would have a near-identical twin in training. It writes `finetune/data/train.jsonl` (3,200 tickets), `val.jsonl` (400) and `test.jsonl` (800, 100 per category).
3. The classic baseline (no Ollama needed):
   ```
   python -m finetune.baseline_nb
   ```
   Expected: accuracy about 0.91, macro F1 about 0.92, in under a second. That's the bar the LLM has to beat.
4. The prompted LLM (Ollama running):
   ```
   python -m finetune.baseline_prompted --limit 160
   python -m finetune.baseline_prompted --limit 160 --shots 2
   ```
   `--limit 160` classifies 20 tickets per category, which keeps it to a few minutes on a laptop.
5. Compare:
   ```
   python -m finetune.compare
   ```

## 3. Fine-tune on Colab

1. Go to colab.research.google.com, File, Upload notebook, and choose `finetune/colab_lora.ipynb`.
2. Runtime, Change runtime type, **T4 GPU**.
3. Runtime, Run all. When asked, upload `train.jsonl`, `val.jsonl` and `test.jsonl` from `finetune/data/`.
4. It scores the base model, trains LoRA adapters for one pass over the training data, scores the fine-tuned model, and downloads `lora.csv` and `base_colab.csv`. Expect about 15–25 minutes in total.
5. Put both files in `finetune/results/` and run `python -m finetune.compare`.

Learners need a Google account. Only masked ticket text and categories are uploaded.

## 4. LLM-as-judge

```
python -m finetune.judge export --n 24
```

This writes 24 reply drafts to `finetune/judge/drafts_to_rate.csv` and the rules to `finetune/judge/RUBRIC.txt`. Each learner opens the CSV in Excel, reads each draft against the rubric, and types `yes` or `no` in `human_pass`, with a few words in `human_note` for each no. Save it as CSV.

```
python -m finetune.judge run --model qwen2.5:1.5b
python -m finetune.judge agree
```

`agree` prints how often the learner and the judge agree, Cohen's kappa, and the drafts the judge passed but the learner failed. If laptops can't run `qwen2.5:1.5b`, use the default model; the agreement will probably be lower, which is itself a useful result.
