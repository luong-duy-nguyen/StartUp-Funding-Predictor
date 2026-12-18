"""Turn cleaned Crunchbase rows into labeled funding-announcement sentences.

Plain English: we write each startup's facts as a short news-style sentence
and remember exactly where the company, amount, date, industry and city sit
in that sentence. Those positions are the "answer key" the model learns from.
"""
import random

LABELS = ["company", "funding amount", "date", "industry", "city"]
FIELD_TO_LABEL = {
    "company": "company",
    "amount": "funding amount",
    "date": "date",
    "industry": "industry",
    "city": "city",
}

# Phrasings used for training and validation.
TRAIN_TEMPLATES = [
    "{company} raised {amount} in total funding. Its first round closed on {date}.",
    "{company}, a {industry} startup based in {city}, has raised {amount} to date.",
    "On {date}, {company} of {city} announced its first funding round, bringing total funding to {amount}.",
    "{industry} company {company} secured {amount} from investors after a first raise on {date}.",
    "Investors have put {amount} into {company}, the {city} {industry} startup, since {date}.",
]

# New phrasings kept back for the "unseen wording" test.
TEST_TEMPLATES = [
    "Total capital raised by {company} ({industry}, {city}) now stands at {amount}, starting with a round on {date}.",
    "Funding news: {city} startup {company} pulled in {amount}; the first check arrived {date}.",
    "Since {date}, the {industry} venture {company} has attracted {amount} in funding.",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]


def format_amount(usd, rng):
    """Write a dollar amount in one of several styles news articles use."""
    usd = float(usd)
    style = rng.choice(["full", "words", "short"])
    if style == "full":
        return f"${usd:,.0f}"
    if usd >= 1_000_000_000:
        value, word, short = usd / 1e9, "billion", "B"
    elif usd >= 1_000_000:
        value, word, short = usd / 1e6, "million", "M"
    else:
        value, word, short = usd / 1e3, "thousand", "K"
    number = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"${number} {word}" if style == "words" else f"${number}{short}"


def format_date(ts, rng):
    """Write a date as 2012-06-30, June 30, 2012 or 30 June 2012."""
    style = rng.choice(["iso", "us", "eu"])
    if style == "iso":
        return ts.strftime("%Y-%m-%d")
    month = MONTHS[ts.month - 1]
    if style == "us":
        return f"{month} {ts.day}, {ts.year}"
    return f"{ts.day} {month} {ts.year}"


def fill_template(template, values):
    """Fill a template and record the character span of every inserted value."""
    text, spans, pos = "", [], 0
    while True:
        start = template.find("{", pos)
        if start == -1:
            text += template[pos:]
            break
        end = template.find("}", start)
        field = template[start + 1:end]
        text += template[pos:start]
        value = values[field]
        spans.append({"start": len(text), "end": len(text) + len(value),
                      "label": FIELD_TO_LABEL[field], "text": value})
        text += value
        pos = end + 1
    return {"text": text, "entities": spans}


def build_example(row, template, rng):
    values = {
        "company": row["name"],
        "amount": format_amount(row["funding_usd"], rng),
        "date": format_date(row["first_funding_date"], rng),
        "industry": row["market"],
        "city": row["city"],
    }
    example = fill_template(template, values)
    example["template"] = template
    return example


def make_splits(df, n_train=600, n_val=100, n_test=200, seed=42):
    """Split startups so no company appears in two sets.

    Returns train, validation, test_seen (training wording) and
    test_unseen (new wording) lists of examples.
    """
    rng = random.Random(seed)
    rows = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    sizes = [n_train, n_val, n_test, n_test]
    needed = sum(sizes)
    if len(rows) < needed:
        raise ValueError(f"Need {needed} rows, have {len(rows)}")

    splits, start = [], 0
    for i, size in enumerate(sizes):
        chunk = rows.iloc[start:start + size]
        start += size
        templates = TEST_TEMPLATES if i == 3 else TRAIN_TEMPLATES
        splits.append([build_example(r, rng.choice(templates), rng) for _, r in chunk.iterrows()])
    return tuple(splits)


def to_gliner_format(example, words_splitter):
    """Convert character spans to GLiNER's word-index format.

    GLiNER trains on {"tokenized_text": [...words], "ner": [[first_word, last_word, label]]}.
    Returns None if an entity does not line up with word boundaries.
    """
    words = list(words_splitter(example["text"]))
    tokens = [w[0] for w in words]
    ner = []
    for ent in example["entities"]:
        idx = [i for i, (_, s, e) in enumerate(words) if s >= ent["start"] and e <= ent["end"]]
        if not idx:
            return None
        first, last = idx[0], idx[-1]
        if words[first][1] != ent["start"] or words[last][2] != ent["end"]:
            return None
        ner.append([first, last, ent["label"]])
    return {"tokenized_text": tokens, "ner": ner}
