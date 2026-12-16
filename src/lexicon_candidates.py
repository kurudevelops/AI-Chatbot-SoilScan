"""Corpus-based lexicon building: list Ilokano words that are not yet in the lexicon.

    py src/lexicon_candidates.py                  # intents + unanswered log
    py src/lexicon_candidates.py corpus/*.txt     # plus extra text files

Extra corpus ideas: transcribed farmer interviews, DA/ATI/BSU Ilokano extension leaflets
(check their licence), your own translated FAQ. One sentence per line.
Writes src/data/lexicon_candidates.csv (word, frequency, example). Annotators add the real
terms to soil_lexicon.csv with their gloss, variants and source.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

from engine import INTENTS_JSON, UNANSWERED_CSV
from lexicon import IL_MARKERS, Lexicon, tokenize
from model import load_corpus

lex = Lexicon()
sentences = [p for p, _ in load_corpus(INTENTS_JSON)]
sentences += [r["text"] for r in csv.DictReader(open(UNANSWERED_CSV, encoding="utf-8"))]
for path in sys.argv[1:]:
    sentences += [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]

known = set(lex.index) | set(lex.variant_map) | IL_MARKERS | {r["il"].lower() for r in lex.rows}
freq, example = Counter(), {}
for s in sentences:
    if lex.detect_lang(s) != "il":
        continue
    for t in tokenize(s):
        if t not in known and len(t) > 2 and not t.isdigit():
            freq[t] += 1
            example.setdefault(t, s)

out = Path(__file__).resolve().parent / "data" / "lexicon_candidates.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["word", "frequency", "example"])
    for word, n in freq.most_common():
        w.writerow([word, n, example[word]])
print(f"{len(freq)} candidate words -> {out}")
