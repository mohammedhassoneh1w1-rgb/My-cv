"""Tests the engine embedded in the notebook. Nothing is downloaded.

Run: pip install pytest torch tokenizers pandas matplotlib python-docx pypdf openpyxl arabic-reshaper python-bidi
     pytest
"""
import io
import json
import random
import sys
import types
from pathlib import Path

import docx
import pytest

NOTEBOOK = Path(__file__).with_name("text_analyst_colab.ipynb")


def load_engine():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = next(s for s in ("".join(c["source"]) for c in cells) if s.startswith("%%writefile"))
    module = types.ModuleType("text_analyst")
    sys.modules["text_analyst"] = module
    exec(compile(source.split("\n", 1)[1], "text_analyst.py", "exec"), module.__dict__)
    return module


ta = load_engine()

GOOD, BAD = ("great", "excellent", "kind", "رائع", "ممتاز"), ("late", "awful", "broken", "سيئ", "متأخر")
EN = """The app is great. The app looks excellent. The app is great and simple.
Delivery was late again. Delivery came late and awful, but the driver was kind. My delivery was broken and late.
Late deliveries rose from 6% to 14%. Please add live tracking."""
AR = """التطبيق رائع وبسيط. هذا التطبيق ممتاز فعلا. التوصيل متأخر دائما. كان التوصيل سيئ هذه المرة.
ارتفعت نسبة التأخير من 6% إلى 14%. يرجى إضافة خدمة تتبع."""


class WordScorer(ta.ToneModel):
    """Stands in for the trained network: scores by a short word list."""

    def __init__(self):
        self.band, self.background, self.opinions = 0.15, {}, {ta.stem(w) for w in GOOD + BAD}
        self.metrics = dict(english=0.9, arabic=0.9, unseen=0.8)

    def score(self, texts, batch_size=0):
        return [0.5 + 0.4 * (any(w in t.lower() for w in GOOD) - any(w in t.lower() for w in BAD)) for t in texts]


def run(text, **options):
    return ta.TextAnalyst(WordScorer(), **options).run([ta.Document("a.txt", text)])


def test_network_learns_from_random_weights_and_survives_saving(tmp_path):
    rng = random.Random(1)
    nouns = "app food room driver price phone hotel staff door menu".split()
    rows = [(f"the {rng.choice(nouns)} and {rng.choice(nouns)} {n} was {rng.choice(GOOD if n % 2 else BAD)}",
             float(n % 2), "ar" if n % 3 else "en") for n in range(1200)]
    rows += [("excellent", 1.0, "words"), ("awful", 0.0, "words")]
    model = ta.ToneModel.train(rows, rows[:50], epochs=3, batch_size=32, vocab=300)
    assert model.metrics["english"] > 0.95 and model.metrics["arabic"] > 0.95
    assert model.tone(model.score(["the menu was excellent"])[0]) == "positive"
    model.save(tmp_path / "m.pt")
    again = ta.ToneModel.load(tmp_path / "m.pt")
    texts = ["the app was late", "x", "", "a great room " * 90]
    assert again.score(texts) == pytest.approx(model.score(texts), abs=1e-4)
    assert again.score(texts, batch_size=1) == pytest.approx(model.score(texts), abs=1e-4)
    assert again.metrics == model.metrics and again.band == model.band
    assert again.opinions == {"excellent", "awful"}


def test_insights_match_the_counts():
    report = run(EN)
    by_id = {f["id"]: f for f in report.findings}
    problem = report.insights[0]
    assert problem["kind"] == "problem" and problem["priority"] == "high"
    theme = by_id[problem["evidence"][0]]["theme"]
    group = [f for f in report.findings if f["theme"] == theme]
    negative = [f for f in group if f["tone"] == "negative"]
    assert f"{len(negative)} of the {len(group)} passages" in problem["insight"]
    assert all(by_id[e]["tone"] == "negative" and by_id[e]["theme"] == theme for e in problem["evidence"])
    assert {"strength", "figures", "requests"} <= {i["kind"] for i in report.insights}
    assert sum(sum(t.values()) for _, t in report.theme_table()) == len(report.findings)


def test_main_problem_has_the_most_negative_passages():
    rows = [("Refund", 0.1)] * 2 + [("Delivery", 0.2)] * 3 + [("Delivery", 0.5)] * 2 + [(ta.OTHER, 0.1)] * 8
    model = WordScorer()
    findings = [dict(id=f"E{n}", quote=f"passage {t} number {n}", theme=t, score=s, tone=model.tone(s),
                     kind="statement", source="a", part=n) for n, (t, s) in enumerate(rows, 1)]
    kinds = {i["kind"]: i["title"] for i in ta.TextAnalyst(model).derive_insights(
        findings, {"Refund": set(), "Delivery": set()}, "en")}
    assert "Delivery" in kinds["problem"] and "Refund" in kinds["problem2"]


@pytest.mark.parametrize("text", [EN, AR])
def test_every_quote_is_exact(text):
    report = run(text)
    assert report.insights and all(i["evidence"] for i in report.insights)
    assert all(f["quote"] in text for f in report.findings)


def test_contrast_is_split():
    assert ta.split_passages("The app is easy to use, but it arrived two days late.") == [
        "The app is easy to use", "but it arrived two days late."]
    assert ta.split_passages("التطبيق سهل وجميل جدا، لكن التوصيل تأخر يومين.") == [
        "التطبيق سهل وجميل جدا", "لكن التوصيل تأخر يومين."]
    assert ta.split_passages("Nothing but praise from us.") == ["Nothing but praise from us."]


def test_own_themes_are_used():
    report = run(EN, themes="Shipping: delivery, deliveries, driver; Product: app")
    assert {t for t, _ in report.theme_table()} == {"Shipping", "Product", ta.OTHER}


def test_short_and_empty_text():
    assert [i["kind"] for i in run("The sky looked blue today.").insights] == ["overall"]
    with pytest.raises(ValueError, match="no text"):
        run("...")


def test_sources_are_compared():
    good, bad = ta.Document("north", "The food was great.\n" * 12), ta.Document("south", "The food was awful.\n" * 12)
    report = ta.TextAnalyst(WordScorer()).run([good, bad])
    gap = next(i for i in report.insights if i["kind"] == "sources")
    assert "“south”" in gap["title"] and "100%" in gap["insight"] and "0%" in gap["insight"]


def test_text_helpers():
    assert ta.numbers_in("1,200 and 3.50 and ١٩ and 7%") == {"1200", "3.5", "19", "7"}
    assert ta.model_text("@Air #Late أَهلاً http://x.co 45") == "late اهلا 0"
    assert ta.stem("refunds") == ta.stem("refund") and ta.stem("deliveries") == ta.stem("delivery")
    assert ta.stem("التطبيق") == ta.stem("تطبيق")
    assert ta.detect_language(AR) == "ar" and ta.detect_language(EN) == "en"


def test_loaders(tmp_path):
    import pandas as pd
    df = pd.DataFrame({"id": ["1", "2"], "comment": ["Good; really, good service", "Bad"]})
    assert ta.load_document("a.csv", df.to_csv(index=False).encode()).text.endswith("\n\nBad")
    assert ta.load_document("a.csv", b"comment\nvery nice\nnot nice").text == "very nice\n\nnot nice"
    book = io.BytesIO()
    df.to_excel(book, index=False)
    assert ta.load_document("a.xlsx", book.getvalue(), "comment").text.startswith("Good")
    word = docx.Document()
    word.add_paragraph("Hello")
    word.add_table(1, 2).rows[0].cells[1].text = "Cell"
    word.save(tmp_path / "a.docx")
    assert "Cell" in ta.load_document("a.docx", (tmp_path / "a.docx").read_bytes()).text
    assert ta.load_document("a.txt", AR.encode("utf-16")).text == AR
    with pytest.raises(ValueError, match="no readable text"):
        ta.load_document("a.txt", b"  ")
    with pytest.raises(ValueError, match="not found"):
        ta.load_document("a.csv", b"x\n1", "missing")


@pytest.mark.parametrize("text,lang", [(EN, "en"), (AR, "ar")])
def test_files_are_written(tmp_path, text, lang):
    report = run(text)
    assert report.lang == lang
    paths = ta.save_report(report, tmp_path)
    assert all(p.stat().st_size > 0 for p in paths)
    body = docx.Document(paths[0])
    assert body.paragraphs[0].text == report.title
    assert ("w:bidi/" in body.element.xml) == (lang == "ar")
    assert "{" not in ta.to_markdown(report)


def test_long_reports_shorten_the_appendix():
    report = run("\n".join(f"The app is great, case {n}." for n in range(150)))
    assert len(ta._appendix_rows(report)) == ta.APPENDIX_ROWS + 1
    assert "findings.csv" in ta.to_markdown(report)
