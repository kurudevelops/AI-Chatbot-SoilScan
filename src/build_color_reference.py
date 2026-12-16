"""Build src/data/soil_color_reference.json from the scan training features, so AgriBot can
describe a new soil relative to the image module's reference photos ("darker than 80% of our samples").

    py src/build_color_reference.py path/to/features_88.pkl

Rerun whenever the scan dataset grows. Uses the same median CIELAB features as predict_api.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1])  # features_88.pkl: the image module's per-photo feature table
df = pd.read_pickle(src)
F = np.vstack(df["f79"].values)

columns = {"L": F[:, 2], "chroma": F[:, 23], "hue_deg": np.degrees(F[:, 30])}
ref = {
    "source": src.name,
    "n_photos": len(df),
    "n_patterns": int(df["pattern"].nunique()),
    "percentiles": {k: np.round(np.percentile(v, range(101)), 3).tolist() for k, v in columns.items()},
}
out = Path(__file__).resolve().parent / "data" / "soil_color_reference.json"
out.write_text(json.dumps(ref), encoding="utf-8")
print(f"{ref['n_photos']} photos / {ref["n_patterns"]} NPK patterns -> {out}")
