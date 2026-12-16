"""Describe a soil from its colour profile, ranked against the image module's reference photos."""
import bisect
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TEXT = json.loads((DATA / "soil_descriptions.json").read_text(encoding="utf-8"))
REFERENCE = json.loads((DATA / "soil_color_reference.json").read_text(encoding="utf-8"))


def _rank(key, value):
    """Percentile rank (0-100) of a colour value within the reference photos."""
    return min(100, bisect.bisect_left(REFERENCE["percentiles"][key], value))


def describe(scan, lang, npk_line):
    """Describe the soil in `scan` (needs L, chroma, hue_deg) in `lang`; `npk_line` is the
    scan's N/P/K summary, placed after the colour description."""
    try:
        L, chroma, hue = (float(scan[k]) for k in ("L", "chroma", "hue_deg"))
    except (KeyError, TypeError, ValueError):
        return f"{TEXT['no_profile'][lang]}\n{npk_line}"

    r_L, r_c, r_h = _rank("L", L), _rank("chroma", chroma), _rank("hue_deg", hue)
    tone = "dark" if r_L < 33 else "light" if r_L > 67 else "medium"
    hue_word = "reddish" if r_h < 33 else "yellowish" if r_h > 67 else None
    grey = r_c < 10
    name = " ".join([tone] + (["greyish"] if grey else []) + ([hue_word] if hue_word else []) + ["brown"])

    n = f"{REFERENCE['n_photos']:,}"
    lines = [TEXT["name"][lang].format(name=name),
             TEXT[tone][lang].format(pct=100 - r_L if tone == "dark" else r_L, n=n)]
    if hue_word:
        lines.append(TEXT[hue_word][lang])
    if grey:
        lines.append(TEXT["greyish"][lang])
    lines.append(npk_line)
    if scan.get("qc"):
        lines.append(TEXT["photo_note"][lang].format(qc=scan["qc"]))
    lines.append(TEXT["caveat"][lang])
    return "\n".join(lines)
