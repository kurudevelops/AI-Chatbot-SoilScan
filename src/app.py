"""AgriBot-CAR: read a soil photo with the trained NPK model, then talk about it.

Run from the repository root:
    py -m streamlit run src/app.py
"""
import hashlib

import streamlit as st

from engine import MODEL_PATH, ChatEngine
from soil_scan import photo_input, read_soil, scan_context, show_reading

LANGS = {"Auto (match my message)": "auto", "English": "en", "Ilokano": "il"}
QUICK = ["Describe my soil", "What fertilizer should I use?", "How accurate is the AI?", "What is NPK?"]
WELCOME = ("Hello! Take or upload a soil photo above and I will read it for you. You can also ask me "
           "about NPK, fertilizer, soil colour, or \"what is <word>\", in English or Ilokano.")

st.set_page_config(page_title="AgriBot-CAR", page_icon="🌱", layout="centered")


@st.cache_resource(show_spinner="Preparing the chatbot...")
def load_engine():
    if not MODEL_PATH.exists():  # first run: train (seconds) so the model matches this scikit-learn
        from train import train
        train()
    return ChatEngine()


def show(text):
    """Render engine text: keep its line breaks and end bullet lists cleanly."""
    out, prev_bullet = [], False
    for line in text.split("\n"):
        bullet = line.startswith("- ")
        if prev_bullet and not bullet:
            out.append("")
        out.append(line)
        prev_bullet = bullet
    st.markdown("  \n".join(out))


engine = load_engine()
for key, default in (("messages", []), ("scan", None), ("result", None), ("image_id", None)):
    st.session_state.setdefault(key, default)

with st.sidebar:
    lang = LANGS[st.radio("Reply language / Pagsasao", list(LANGS))]
    if st.button("Start over", width="stretch"):
        for key in ("messages", "scan", "result", "image_id"):
            st.session_state.pop(key)
        st.rerun()
    st.divider()
    st.caption(
        "AgriBot-CAR estimates Nitrogen, Phosphorus and Potassium levels (Low / Medium / High) "
        "from a photo of soil and answers questions in English and Ilokano. It is a screening "
        "aid, not a substitute for a laboratory soil test."
    )

st.title("🌱 AgriBot-CAR")
st.caption("Photo-based soil reading with a bilingual (English / Ilokano) soil assistant")

# 1. Soil scan: a new photo is read once, then the chat opens with its description.
image = photo_input()
if image is not None:
    image_id = hashlib.md5(image.getvalue()).hexdigest()
    if image_id != st.session_state.image_id:
        st.session_state.image_id = image_id
        with st.spinner("Reading your soil..."):
            result = read_soil(image)
        if result.get("status") != "success":
            st.session_state.result, st.session_state.scan = None, None
            st.error(result.get("message", "Could not read this photo. Please try another one."))
        else:
            st.session_state.result = result
            st.session_state.scan = scan_context(result)
            opening = engine.describe_soil(st.session_state.scan, "il" if lang == "il" else "en")
            st.session_state.messages = [{"role": "assistant", "content": opening}]

if st.session_state.result:
    show_reading(st.session_state.result)

# 2. Chat about the soil.
st.subheader("2. Ask AgriBot")
if not st.session_state.messages:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        show(m["content"])

cols = st.columns(len(QUICK))
clicked = next((q for q, c in zip(QUICK, cols) if c.button(q, width="stretch")), None)
prompt = st.chat_input("Ask about your soil... / Agdamagka maipapan iti dagam...") or clicked
if prompt:
    out = engine.reply(prompt, lang, st.session_state.scan)
    answer = out["reply"]
    if out["suggestions"]:
        answer += "\n\n*You can try:* " + " · ".join(out["suggestions"])
    st.session_state.messages += [{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": answer}]
    st.rerun()
