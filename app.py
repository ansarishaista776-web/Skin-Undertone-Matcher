import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from modules.color_extraction import extract_skin_colour
from modules.face_detection import detect_faces
from modules.lighting_check import ADVICE, check_quality
from modules.shade_matching import match_shades
from modules.skin_segmentation import create_skin_mask
from modules.undertone_prediction import predict_skin
from utils.color_utils import normalize_lighting

st.set_page_config(page_title="SKINMATCH AI", page_icon="🌸", layout="centered")

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600&family=Poppins:wght@400;500&display=swap');
html, body, p, label, button { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(170deg, #FAF7F2 55%, #F6E4E2); }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }
.hero { text-align: center; padding: 1rem 0 1.5rem; }
.hero h1 { font-size: clamp(2.4rem, 8vw, 4rem); margin: 0; color: #29272A; }
.hero p { color: #77716F; font-size: 1.05rem; }
.swatches { display: flex; height: 56px; border-radius: 28px; overflow: hidden;
            border: 2px solid #C5A46D; }
.swatches div { flex: 1; }
.shade { display: flex; gap: 16px; align-items: center; background: #FFFFFF;
         color: #29272A; border-radius: 16px; padding: 14px; margin-bottom: 10px;
         box-shadow: 0 4px 14px rgba(167,123,134,.15);
         font-family: 'Poppins', sans-serif; }
.shade span { color: #77716F; font-size: .85rem; }
.dot { width: 58px; height: 58px; border-radius: 50%; flex: none;
       border: 2px solid #C5A46D; }
</style>
""")

# Hero
try:
    shades = pd.read_csv("dataset/foundation_shades.csv")
    strip = shades[(shades["product_type"] == "Foundation") &
                   (shades["undertone"] == "Neutral")]
    blocks = "".join(f'<div style="background:{h}"></div>' for h in strip["hex"])
except (OSError, KeyError, pd.errors.EmptyDataError):
    blocks = ""

st.html(f"""
<div class="hero">
  <h1>SKINMATCH AI</h1>
  <p>Discover Your True Tone. Find Your Perfect Match.</p>
  <div class="swatches">{blocks}</div>
</div>
""")

st.subheader("Upload your photo")
st.write("Face a window in daylight, with no filter and no makeup if possible.")
uploaded = st.file_uploader("Choose a JPG or PNG photo", type=["jpg", "jpeg", "png"])
correct_light = st.checkbox("Correct the lighting colour", value=True)
st.caption("Your photo is processed for this session and not saved by this app.")

if not uploaded:
    st.stop()

try:
    photo = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("This file could not be read. Upload a different JPG or PNG.")
    st.stop()

st.image(photo, caption="Your photo", width="stretch")

rgb = np.array(photo)
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

# Quality check
with st.spinner("Checking your photo"):
    faces = detect_faces(bgr)
    report = check_quality(bgr, faces)

st.subheader("Image quality report")
for message in report["errors"]:
    st.error(message)
for message in report["warnings"]:
    st.warning(message)
if not report["suitable"]:
    st.info(ADVICE)
    st.stop()
st.success("This photo passed the quality checks.")

# Analysis
with st.spinner("Analysing your skin"):
    mask = create_skin_mask(bgr, faces[0])
    working = normalize_lighting(bgr) if correct_light else bgr
    colour = extract_skin_colour(working, mask)

st.subheader("Face and skin regions")
dots = rgb.copy()
for point in faces[0]:
    cv2.circle(dots, point, max(1, photo.width // 400), (0, 255, 0), -1)
overlay = rgb.copy()
overlay[mask == 255] = (0, 255, 0)
regions = cv2.addWeighted(overlay, 0.4, rgb, 0.6, 0)

left, middle, right = st.columns(3)
left.image(dots, caption="Face landmarks")
middle.image(regions, caption="Sampling regions")
right.image(mask, caption="Skin mask")

st.subheader("Your skin colour")
st.html(f'''<div class="shade"><div class="dot" style="background:{colour["hex"]}"></div>
<div><b>{colour["hex"]}</b><br><span>RGB {colour["rgb"]}<br>LAB {colour["lab"]}</span></div></div>''')

try:
    prediction = predict_skin(colour["lab"])
    first, second = st.columns(2)
    first.metric("Skin depth", prediction["depth"])
    second.metric("Undertone", prediction["undertone"])
    st.caption("Prototype models trained on synthetic data. Accuracy on real "
               "faces has not been measured.")
except FileNotFoundError:
    st.error("Model files are missing. Run: python -m training.train_models")

# Shade recommendations
st.subheader("Your closest shades")
st.caption("Demo shades, not real products. A lower CIEDE2000 value is a closer colour.")
for tab, kind in zip(st.tabs(["Foundation", "Concealer"]), ["Foundation", "Concealer"]):
    with tab:
        try:
            result = match_shades(colour["rgb"], colour["lab"], kind)
        except ValueError as error:
            st.error(str(error))
            continue
        for _, s in result.iterrows():
            st.html(f'''<div class="shade">
<div class="dot" style="background:{s["hex"]}"></div>
<div><b>{s["brand"]} {s["product"]}: {s["shade_name"]}</b> ({s["shade_code"]})<br>
<span>{s["hex"]}<br>CIEDE2000 {s["ciede2000"]:.2f}, LAB {s["lab_distance"]:.2f},
RGB {s["rgb_distance"]:.2f}</span></div></div>''')