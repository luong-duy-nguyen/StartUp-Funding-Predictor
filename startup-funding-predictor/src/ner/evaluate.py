"""Score entity predictions and run the models on lists of sentences.

Plain English: a prediction counts as correct only if the model finds the
exact same piece of text AND gives it the right label. From that we compute
precision (how many of its answers were right), recall (how many of the true
answers it found) and F1 (one number that balances the two).
"""
import pandas as pd


def _key(ent):
    return (int(ent["start"]), int(ent["end"]), ent["label"])


def score(gold_examples, predictions, labels):
    """Return a table of precision, recall and F1 for each label plus overall."""
    counts = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    for example, preds in zip(gold_examples, predictions):
        gold = {_key(e) for e in example["entities"]}
        pred = {_key(p) for p in preds if p["label"] in counts}
        for start, end, label in pred & gold:
            counts[label]["tp"] += 1
        for start, end, label in pred - gold:
            counts[label]["fp"] += 1
        for start, end, label in gold - pred:
            counts[label]["fn"] += 1

    rows = []
    for label, c in counts.items():
        rows.append({"label": label, **c})
    total = {k: sum(r[k] for r in rows) for k in ["tp", "fp", "fn"]}
    rows.append({"label": "ALL (micro)", **total})

    table = pd.DataFrame(rows).set_index("label")
    table["precision"] = table["tp"] / (table["tp"] + table["fp"]).where(lambda s: s > 0)
    table["recall"] = table["tp"] / (table["tp"] + table["fn"]).where(lambda s: s > 0)
    table["f1"] = 2 * table["precision"] * table["recall"] / (table["precision"] + table["recall"])
    return table.fillna(0).round(3)


def predict_gliner(model, examples, labels, threshold=0.5):
    """Run a GLiNER model on every sentence and keep start, end and label."""
    out = []
    for example in examples:
        ents = model.predict_entities(example["text"], labels, threshold=threshold)
        out.append([{"start": e["start"], "end": e["end"], "label": e["label"], "text": e["text"]} for e in ents])
    return out


def error_examples(gold_examples, predictions, n=5):
    """Return a few sentences where the model's answer differs from the answer key."""
    rows = []
    for example, preds in zip(gold_examples, predictions):
        gold = {_key(e) for e in example["entities"]}
        pred = {_key(p) for p in preds}
        if gold != pred:
            text = example["text"]
            rows.append({
                "sentence": text,
                "missed": [text[s:e] + f" ({l})" for s, e, l in sorted(gold - pred)],
                "wrong": [text[s:e] + f" ({l})" for s, e, l in sorted(pred - gold)],
            })
        if len(rows) == n:
            break
    return pd.DataFrame(rows)
