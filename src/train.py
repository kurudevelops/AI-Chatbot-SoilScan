"""Train AgriBot and save src/data/agribot_model.joblib.

    py src/train.py                # with lexicon augmentation (default)
    py src/train.py --no-augment

Retrain whenever intents.json or soil_lexicon.csv changes. app.py and gui.py call train()
automatically if the model file is missing.
"""
import argparse

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score

from engine import INTENTS_JSON, MODEL_PATH
from lexicon import Lexicon
from model import augment, build_pipeline, load_corpus


def train(use_augmentation=True):
    lex = Lexicon()
    samples = load_corpus(INTENTS_JSON)
    print(f"{len(samples)} annotated patterns, {len({t for _, t in samples})} intents")

    # Cross-validate on the original (non-augmented) patterns only.
    X = [lex.normalize(t) for t, _ in samples]
    y = [tag for _, tag in samples]
    cv = cross_val_score(build_pipeline(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                         scoring="f1_macro")
    print(f"5-fold CV macro-F1 (no augmentation): {cv.mean():.3f} ± {cv.std():.3f}")

    if use_augmentation:
        samples = augment(samples, lex)
        print(f"{len(samples)} patterns after lexicon augmentation")

    pipe = build_pipeline().fit([lex.normalize(t) for t, _ in samples], [tag for _, tag in samples])
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-augment", action="store_true")
    train(use_augmentation=not ap.parse_args().no_augment)
