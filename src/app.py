"""Streamlit web app: detect plant species and leaf disease from a photo.

Run from the project folder:  streamlit run src\\app.py
"""
import cv2
import numpy as np
import streamlit as st

from predictor import LABELS, MODEL_PATH, annotate, describe, load_model, predict

st.set_page_config(page_title="Plant Species & Disease Detection", page_icon="🌿", layout="centered")

STYLE = """
<style>
.block-container {padding-top: 1.5rem; max-width: 880px;}
#MainMenu, footer {visibility: hidden;}

.hero {
    background: linear-gradient(135deg, #14532d 0%, #16a34a 55%, #84cc16 100%);
    border-radius: 22px; padding: 2.4rem 2rem; text-align: center; color: #fff;
    box-shadow: 0 10px 28px rgba(22, 101, 52, .30); margin-bottom: 1.4rem;
}
.hero .leaf {font-size: 3.2rem; line-height: 1;}
.hero h1 {color: #fff; font-size: 2.3rem; font-weight: 800; margin: .5rem 0 .4rem 0; padding: 0;}
.hero p {color: #ecfccb; font-size: 1.05rem; margin: 0 auto; max-width: 560px;}
.badges {margin-top: 1.1rem;}
.badge {
    display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
    color: #fff; border-radius: 999px; padding: .25rem .85rem; margin: .15rem; font-size: .85rem;
}

.section {font-size: 1.15rem; font-weight: 700; color: #166534; margin: 1.6rem 0 .6rem 0;}

.card {
    background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 16px;
    padding: 1rem .6rem; text-align: center; height: 100%;
    transition: transform .15s ease, box-shadow .15s ease;
}
.card:hover {transform: translateY(-4px); box-shadow: 0 8px 18px rgba(22,101,52,.18);}
.card .emoji {font-size: 2.2rem;}
.card .name {font-weight: 700; color: #14532d; margin-top: .2rem;}
.card .meta {color: #4b5563; font-size: .8rem;}

.step {
    background: #ffffff; border: 1px solid #e5e7eb; border-left: 5px solid #16a34a;
    border-radius: 12px; padding: .8rem 1rem; margin-bottom: .6rem; color: #1f2937;
}
.step b {color: #166534;}

div.stButton > button, div.stDownloadButton > button {
    border-radius: 14px; font-weight: 700; font-size: 1.05rem; padding: .85rem 1rem;
    border: 2px solid #16a34a; color: #166534; background: #f0fdf4;
    transition: all .15s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    background: #16a34a; color: #fff; border-color: #16a34a; transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(22,163,74,.35);
}
.foot {text-align: center; color: #6b7280; font-size: .8rem; margin-top: 2rem;}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


def go(page):
    st.session_state.page = page


def decode(file):
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that image. Try a different file.")
    return img


def show_result(img_bgr, file_stem):
    with st.spinner("Analysing leaf..."):
        result = predict(get_model(), img_bgr)
    labelled = annotate(img_bgr, result)

    st.image(cv2.cvtColor(labelled, cv2.COLOR_BGR2RGB), use_column_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Species", result["species"])
    c2.metric("Confidence", f"{result['confidence']:.1%}")
    if result["healthy"]:
        st.success(f"Condition: **{result['condition']}**")
    else:
        st.error(f"Condition: **{result['condition']}**")
    if result["confidence"] < 0.5:
        st.warning("Low confidence. Use a clear, well-lit photo of a single leaf filling most of the frame.")

    st.subheader("Top 5 predictions")
    for name, p in result["ranking"][:5]:
        species, condition, _ = describe(name)
        st.progress(p, text=f"{species}: {condition} ({p:.1%})")

    with st.expander("Species probability"):
        for species, p in result["species_probs"].items():
            st.progress(min(p, 1.0), text=f"{species} ({p:.1%})")

    ok, buf = cv2.imencode(".png", labelled)
    if ok:
        st.download_button("Save result image", buf.tobytes(),
                           file_name=f"{file_stem}_result.png", mime="image/png")


def front_page():
    st.markdown(
        """
        <div class="hero">
            <div class="leaf">🌿</div>
            <h1>Plant Species &amp; Disease Detection</h1>
            <p>Take or upload a photo of a leaf. The app tells you which plant it is
            and whether it is healthy or has a disease, insect damage or a nutrient problem.</p>
            <div class="badges">
                <span class="badge">41 conditions</span>
                <span class="badge">4 crops</span>
                <span class="badge">CNN + OpenCV</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section">Choose how to add your leaf photo</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.button("📁  Select photo from device", on_click=go, args=("upload",), use_container_width=True)
    c2.button("📷  Take photo", on_click=go, args=("camera",), use_container_width=True)

    st.markdown('<div class="section">Supported plants</div>', unsafe_allow_html=True)
    crops = [("🍇", "Grape", 9, 2197), ("🥜", "Groundnut", 13, 2484),
             ("🍏", "Guava", 10, 2360), ("🌱", "Soybean", 9, 2428)]
    for col, (emoji, name, n_classes, n_images) in zip(st.columns(4), crops):
        col.markdown(
            f'<div class="card"><div class="emoji">{emoji}</div><div class="name">{name}</div>'
            f'<div class="meta">{n_classes} classes<br>{n_images:,} photos</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section">How it works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="step"><b>1. Add a photo.</b> Upload one or use your camera.</div>'
        '<div class="step"><b>2. Analyse.</b> The CNN checks the leaf and gives a probability for every class.</div>'
        '<div class="step"><b>3. Get the result.</b> See the species, the condition and the confidence, '
        'then save the labelled image.</div>',
        unsafe_allow_html=True,
    )
    st.caption("Tip: use a clear, well-lit photo with one leaf filling most of the picture.")

    with st.expander("See all conditions the model can detect"):
        by_species = {}
        for species, conditions in LABELS.values():
            by_species.setdefault(species, []).append(" + ".join(conditions) or "Healthy")
        for species, items in by_species.items():
            st.markdown(f"**{species}**: " + ", ".join(sorted(items)))

    st.markdown('<div class="foot">Built with TensorFlow, OpenCV and Streamlit</div>', unsafe_allow_html=True)


def upload_page():
    st.button("← Back to options", on_click=go, args=("home",))
    st.header("Select photo from device")
    file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if file is not None:
        img = decode(file)
        if img is not None:
            show_result(img, file.name.rsplit(".", 1)[0])


def camera_page():
    st.button("← Back to options", on_click=go, args=("home",))
    st.header("Take photo")
    st.caption("Hold one leaf in front of the camera, then click Take Photo. Click Clear photo to take another.")
    file = st.camera_input("Camera", label_visibility="collapsed")
    if file is not None:
        img = decode(file)
        if img is not None:
            show_result(img, "camera_leaf")


if not MODEL_PATH.exists():
    st.title("🌿 Plant Species & Disease Detection")
    st.error(f"Trained model not found at `{MODEL_PATH}`. Run `Notebook/TrainModel.ipynb` first.")
    st.stop()

st.session_state.setdefault("page", "home")
{"home": front_page, "upload": upload_page, "camera": camera_page}[st.session_state.page]()
