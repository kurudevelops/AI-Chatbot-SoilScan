"""Compare the original chatbot (v1) with the new pipeline on src/data/test_set.csv.

    py src/evaluate.py   -> prints a table and writes docs/eval.md

Each test item expects an intent tag, "glossary" (lexicon lookup), or "none" (should be
rejected with the fallback). A system is correct when its final decision matches.
"""
import csv
import re
from collections import defaultdict

import numpy as np
from sklearn.neural_network import MLPClassifier

from engine import SRC_DIR, INTENTS_JSON, ChatEngine
from lexicon import Lexicon
from model import augment, build_pipeline, load_corpus

LEGACY = SRC_DIR / "data" / "intents_v1.json"
TEST = SRC_DIR / "data" / "test_set.csv"
MERGED = {"ai_accuracy_detailed": "ai_accuracy", "limitations_disclaimer": "ai_limitations",
          "ai_stack_model": "ai_process"}  # v1 tags that were merged in v2


class V1Baseline:
    """Re-creation of the original bot: word bag-of-words + 2x64 MLP, conf 0.75 / margin 0.25.
    (sklearn MLP instead of PyTorch, regex tokens instead of NLTK; same design.)"""
    STOP = {"ti", "a", "iti", "ken", "nga", "ket", "kadagiti", "ni", "dagiti", "idi", "ang", "mga",
            "ng", "sa", "at", "ay", "na", "pa", "ba", "is", "are", "the", "of"}

    def _tok(self, s):
        return [w for w in re.findall(r"\w+", s.lower()) if w not in self.STOP]

    def __init__(self):
        samples = load_corpus(LEGACY)
        self.vocab = sorted({w for p, _ in samples for w in self._tok(p)})
        X = np.array([self._bow(p) for p, _ in samples])
        self.clf = MLPClassifier((64, 64), max_iter=500, random_state=42).fit(X, [t for _, t in samples])

    def _bow(self, s):
        toks = set(self._tok(s))
        return np.array([w in toks for w in self.vocab], dtype=np.float32)

    def decide(self, text):
        x = self._bow(text)
        if x.sum() == 0:
            return "none"
        p = self.clf.predict_proba([x])[0]
        o = p.argsort()[::-1]
        if p[o[0]] < 0.75 or p[o[0]] - p[o[1]] < 0.25:
            return "none"
        tag = self.clf.classes_[o[0]]
        return MERGED.get(tag, tag)


def engine_decider(pipeline, use_norm, lex):
    eng = ChatEngine(pipeline=pipeline, lexicon=lex, use_normalization=use_norm, log_path=None)
    return lambda text: eng.reply(text, scan={"N": "L", "P": "M", "K": "H"})["intent"] or "none"


TEST_SETS = [
    ("Test set A (original)", TEST,
     "real user queries from `unanswered.csv` plus author-written paraphrases in English and Ilokano, "
     "including Ilokano questions mixed with Tagalog words"),
    ("Test set B (new)", SRC_DIR / "data" / "test_set_v2.csv",
     "English and Ilokano questions written by the authors before the December 16 data was added, "
     "then frozen (SHA-256 recorded in the paper)"),
]
GROUPS = ["existing intents", "new capability", "out-of-scope (reject)"]


def group(r):
    if r["expected"] == "none":
        return "out-of-scope (reject)"
    if r["expected"] in ("glossary", "my_scan_result", "describe_soil"):
        return "new capability"
    return "existing intents"


def score(decide, tests):
    hit, tot, misses = defaultdict(int), defaultdict(int), []
    for r in tests:
        got = decide(r["text"])
        ok = got == r["expected"]
        for key in (group(r), "lang:" + r["lang"]):
            tot[key] += 1
            hit[key] += ok
        if not ok:
            misses.append(f"{r['text']!r}: expected {r['expected']}, got {got}")
    return hit, tot, misses


def main():
    lex = Lexicon()
    base = load_corpus(INTENTS_JSON)
    aug = augment(base, lex)

    def fit(samples, norm):
        prep = lex.normalize if norm else str.lower
        return build_pipeline().fit([prep(t) for t, _ in samples], [y for _, y in samples])

    systems = {
        "v1: word BoW + MLP (original)": V1Baseline().decide,
        "v2: char+word TF-IDF + LR": engine_decider(fit(base, False), False, lex),
        "v2 + lexicon normalization": engine_decider(fit(base, True), True, lex),
        "v2 + normalization + augmentation": engine_decider(fit(aug, True), True, lex),
    }
    final = list(systems)[-1]

    out = ["# AgriBot evaluation", "",
           f"Training corpus: {len(base)} annotated utterances ({len(aug)} after augmentation). "
           "None of the test questions appear in the training patterns. Confidence thresholds "
           "(0.45 / margin 0.15) were fixed before testing.", ""]
    for title, path, desc in TEST_SETS:
        tests = list(csv.DictReader(open(path, encoding="utf-8")))
        langs = sorted({r["lang"] for r in tests})
        out += [f"## {title}: {len(tests)} questions (`src/data/{path.name}`)", "", desc[0].upper() + desc[1:] + ".", "",
                "| System | Overall | " + " | ".join(GROUPS) + " | " + " | ".join(langs) + " |",
                "|---|---|" + "---|" * (len(GROUPS) + len(langs))]
        for name, decide in systems.items():
            hit, tot, misses = score(decide, tests)
            n = sum(hit[g] for g in GROUPS)
            cells = [f"{hit[g]}/{tot[g]}" for g in GROUPS] + [f"{hit['lang:' + l]}/{tot['lang:' + l]}" for l in langs]
            out.append(f"| {name} | {n}/{len(tests)} ({n / len(tests):.0%}) | " + " | ".join(cells) + " |")
            if name == final:
                final_misses = misses
        out += ["", f"Remaining errors ({final}):", "", *[f"- {m}" for m in final_misses], ""]

    report = "\n".join(out)
    (SRC_DIR.parent / "docs").mkdir(exist_ok=True)
    (SRC_DIR.parent / "docs" / "eval.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
