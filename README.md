# AI-Chatbot-SoilScan (AgriBot-CAR)

A soil advisory chatbot for the Cordillera Administrative Region. Take or upload a photo of
soil, the soil image model reads its nitrogen (N), phosphorus (P) and potassium (K) levels,
and the chatbot describes the soil and answers questions about it in **English or Ilokano**
(including Ilokano questions that mix in Tagalog words).

CSE 30 (Natural Language Processing) term project, Saint Louis University – Baguio.

## Run it

Requires Python 3.10 or newer.

```bash
py -m pip install -r requirements.txt
py -m streamlit run src/app.py     # web app: photo + chat
py src/gui.py                      # desktop chat window (no photo)
```

The chatbot model trains itself in a few seconds the first time it starts
(`src/data/agribot_model.joblib`, not committed).

The photo feature needs the soil image model in `src/soil_model/` (see below). Without it,
the chat still works, but the app will say that the photo reader is unavailable.

## Other commands

| Command | What it does |
|---|---|
| `py src/train.py` | Retrain the chatbot after editing `intents.json` or `soil_lexicon.csv` (`--no-augment` to skip augmentation) |
| `py src/evaluate.py` | Score the original chatbot and the new one on both test sets; writes `docs/eval.md` |
| `py src/triage.py` | Turn logged unanswered questions into `src/data/to_label.csv` for labelling |
| `py src/lexicon_candidates.py` | List frequent Ilokano words that are not yet in the lexicon |
| `py src/build_color_reference.py <features_88.pkl>` | Rebuild the soil colour reference used for soil descriptions |

## What's inside

```
src/
  app.py                 Streamlit web app (photo + chat)
  gui.py                 Tkinter desktop chat
  engine.py              Chat engine: glossary, intent classifier, scan-aware replies
  model.py               Corpus loading, classifier pipeline, code-switching augmentation
  train.py               Training script
  lexicon.py             Lexicon: normalization, language detection, glossary lookup
  soil_scan.py           Calls the soil image model and shows the reading
  soil_description.py    Describes soil colour relative to the reference photos
  evaluate.py            Evaluation against the original chatbot
  triage.py, lexicon_candidates.py, build_color_reference.py   data-growth tools
  data/
    intents.json         Training corpus: 309 questions, 14 intents, English + Ilokano replies
    intents_v1.json      Original corpus (128 questions, 15 intents), kept as the baseline
    soil_lexicon.csv     Soil/agriculture lexicon: 94 entries (English, Ilokano, Tagalog forms)
    test_set.csv         Test set A: 54 questions (incl. real logged questions, Tagalog-mixed)
    test_set_v2.csv      Test set B: 70 English + Ilokano questions, frozen before the data expansion
    unanswered.csv       Log of questions the bot could not answer
    soil_descriptions.json, soil_color_reference.json   Soil description text and reference values
  soil_model/            Soil image model (NOT in this repository; see below)
docs/
  eval.md                Latest evaluation results
  LEXICON.md             Lexicon format and annotation guidelines
  REVIEW.md              Ilokano text that needs native-speaker checking
  added_patterns_dec16.csv   The 163 training questions added on December 16
```

## Results (from `docs/eval.md`)

| System | Test set A (54) | Test set B (70) |
|---|---|---|
| Original chatbot (bag-of-words + neural network) | 37% | 36% |
| New chatbot before the data expansion (146 questions) | 69% | 53% |
| New chatbot after the data expansion (309 questions) | 81% | 70% |

All training questions, test set B and the new lexicon entries were written by the group and
are marked `draft` until a native Ilokano speaker checks them (see `docs/REVIEW.md`).

## The soil image model is not public

`src/soil_model/` (the image model code and `production_stack.joblib`) belongs to a separate,
unpublished DOST-funded project. It is listed in `.gitignore` and must not be pushed to a public
repository. Get it from the project lead and copy it into `src/soil_model/` to enable photo scans.

## Adding data

1. Add questions to `src/data/intents.json` (one intent per question; never the same question
   under two intents). Put about one in four real logged questions into a test set instead.
2. Add words to `src/data/soil_lexicon.csv` (one concept per row; spelling variants in
   `il_variants`). See `docs/LEXICON.md`.
3. Run `py src/train.py`, then `py src/evaluate.py`.
