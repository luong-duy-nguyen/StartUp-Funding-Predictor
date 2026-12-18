"""A rule-based baseline: regular expressions plus lookup lists.

Plain English: before using AI, we check how far simple rules get us.
Amounts and dates follow patterns ($, digits, month names), so a regular
expression can find them. Industries and cities are matched against lists
built from the training data. Company names have no pattern, so the rule
guesses "the words right before a verb like 'raised'".
"""
import re

AMOUNT_RE = re.compile(r"\$\d[\d,]*(?:\.\d+)?(?:\s(?:million|billion|thousand)|[MBK])?")
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_RE = re.compile(rf"\d{{4}}-\d{{2}}-\d{{2}}|{MONTH} \d{{1,2}}, \d{{4}}|\d{{1,2}} {MONTH} \d{{4}}")
COMPANY_RE = re.compile(r"^(.+?)(?:,| raised| secured| has raised)")


class RuleBaseline:
    def __init__(self, train_examples):
        self.industries = sorted({e["text"] for ex in train_examples for e in ex["entities"] if e["label"] == "industry"}, key=len, reverse=True)
        self.cities = sorted({e["text"] for ex in train_examples for e in ex["entities"] if e["label"] == "city"}, key=len, reverse=True)

    @staticmethod
    def _find_terms(text, terms, label):
        found, taken = [], set()
        for term in terms:
            for m in re.finditer(rf"(?<!\w){re.escape(term)}(?!\w)", text):
                span = set(range(m.start(), m.end()))
                if not span & taken:
                    found.append({"start": m.start(), "end": m.end(), "label": label})
                    taken |= span
        return found

    def predict(self, text):
        preds = [{"start": m.start(), "end": m.end(), "label": "funding amount"} for m in AMOUNT_RE.finditer(text)]
        preds += [{"start": m.start(), "end": m.end(), "label": "date"} for m in DATE_RE.finditer(text)]
        preds += self._find_terms(text, self.industries, "industry")
        preds += self._find_terms(text, self.cities, "city")
        m = COMPANY_RE.match(text)
        if m:
            preds.append({"start": m.start(1), "end": m.end(1), "label": "company"})
        return preds

    def predict_all(self, examples):
        return [self.predict(ex["text"]) for ex in examples]
