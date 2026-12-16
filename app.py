"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import torch
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, eval_transform, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")

RESULTS = Path("evaluation_results")
GUIDANCE = {
    "cardboard": "Flatten clean, dry boxes. Remove food-soiled sections before sorting.",
    "glass": "For bottles and jars, empty and rinse them. Check separately for drinking glasses, ceramics, and mirrors.",
    "metal": "Empty and rinse food or drink cans. Check your local collection rules for other metal items.",
    "paper": "Keep paper clean and dry. Check local guidance for coated paper, receipts, and shredded paper.",
    "plastic": "Empty the container and check its shape and resin code against your local accepted-items list.",
}
st.set_page_config(page_title="Smart Bin · Material classifier", page_icon="♻️")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def try_page(model):
    st.header("Identify a material")
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    file = (st.file_uploader("Choose a JPG or PNG", type=["jpg", "jpeg", "png"])
            if source == "Upload" else st.camera_input("Photograph one item"))
    if file is None:
        st.caption("For best results, frame a single item in good light.")
        return
    try:
        with Image.open(file) as original:
            if original.width * original.height > 24000000:
                st.warning("Choose a photo under 24 megapixels.")
                return
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This photo could not be opened. Try a JPG or PNG.")
        return
    scores = predict(model, [image])[0]
    best = int(scores.argmax())
    material = CLASSES[best]
    preview, result = st.columns(2)
    preview.image(ImageOps.contain(image, (800, 800)), caption="Your photo")
    with result:
        st.subheader(material.capitalize())
        st.metric("Top softmax score", f"{scores[best]:.1%}")
        if scores[best] < 0.65:
            st.warning("Low model confidence. Try another angle or check the material label.")
        st.write(GUIDANCE[material])
        st.caption("Local recycling rules vary. Check your collection service.")
    st.subheader("Material scores")
    st.caption("Softmax scores sum to 100%. They are uncalibrated. The low-confidence flag uses a 65% display threshold.")
    st.dataframe(pd.DataFrame({"Material": CLASSES, "Score": scores.tolist()})
                 .sort_values("Score", ascending=False), hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn(
                     "Softmax score", min_value=0, max_value=1, format="percent")})
    if st.checkbox("Show Grad-CAM for this prediction"):
        st.image(gradcam(model, image, best), caption="Predicted-class Grad-CAM", width=320)
        st.caption("Warm areas approximately indicate regions that influenced this prediction. The map has coarse spatial resolution.")


def gradcam(model, image, target):
    features = model.features(eval_transform(image).unsqueeze(0)).detach().requires_grad_()
    logits = model.classifier(model.avgpool(features).flatten(1))
    grad, = torch.autograd.grad(logits[0, target], features)
    heat = (grad.mean((2, 3), keepdim=True) * features.detach()).sum(1).relu()[0]
    gray = Image.fromarray((255 * heat / heat.max().clamp_min(1e-12)).byte().numpy())
    base = image.resize((224, 224), Image.Resampling.BILINEAR)
    colors = ImageOps.colorize(gray.resize(base.size, Image.Resampling.BILINEAR),
                               black="#18264c", mid="#db5461", white="#ffef69")
    return Image.blend(base, colors, 0.45)


def about_page():
    st.header("Model & evidence")
    st.write("Smart Bin identifies five common waste materials to help people decide how to sort an item. "
             "It pairs material-specific guidance with a low-score warning and an optional visual explanation.")
    left, right = st.columns(2)
    left.metric("Validation accuracy", "83 / 100")
    right.metric("Macro F1", "0.829836")
    st.subheader("Training and selection")
    st.write("The dataset contains 500 labeled images, 100 per class. A fixed stratified split "
             "(seed 42) reserved 400 for training and 100 for validation. EXP-401 used an "
             "ImageNet-pretrained EfficientNet B0 with a frozen backbone and trained classifier head. "
             "Light flips, rotations and color jitter augmented training images. Epoch 7 was selected.")
    runs = pd.read_csv(RESULTS / "experiments.csv")
    st.dataframe(runs[["model", "val_accuracy", "macro_f1"]].rename(columns={
        "model": "Experiment", "val_accuracy": "Accuracy", "macro_f1": "Macro F1"}),
        hide_index=True, column_config={"Accuracy": st.column_config.NumberColumn(format="percent"),
                                       "Macro F1": st.column_config.NumberColumn(format="%.6f")})
    st.subheader("Confusion matrix")
    st.caption("Rows show actual materials. Columns show predictions. Each row contains 20 images.")
    st.table(pd.read_csv(RESULTS / "confusion_matrix.csv").set_index("actual"))
    st.write("Four metal items were classified as glass, the most frequent error. One image changes "
             "class recall by five percentage points. The same split guided checkpoint selection, "
             "so the small macro F1 lead over the baseline needs independent validation.")
    st.image(str(RESULTS / "gradcam.jpg"), caption="Validation Grad-CAM examples for two errors and one correct prediction. Each map is scaled separately.")


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Team submission")
    st.link_button("View public leaderboard ↗", "https://smart-bin-j11f.onrender.com")
    st.caption("Teams have 10 attempts. Checking the token and preparing the CSV use no attempts.")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        if len(list(TEST_FOLDER.glob("*.jpg"))) != 1040:
            st.error("The competition requires 1,040 JPG files in data/test. Check the deployed dataset.")
            return
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
page = st.radio("Navigation", ["Classify", "About", "Submit"], horizontal=True,
                label_visibility="collapsed")
if page == "About":
    about_page()
else:
    model, version = None, None
    if MODEL_FILE.exists():
        version = MODEL_FILE.stat().st_mtime_ns
        model = get_model(version)
    else:
        st.error("The selected checkpoint is missing. Place EXP-401 model.pt at the repository root.")
    if page == "Submit":
        submit_page(model, version)
    elif model is not None:
        try_page(model)
