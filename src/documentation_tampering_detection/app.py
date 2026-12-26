from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18

from documentation_tampering_detection.data import IMAGE_TRANSFORM


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_finetuned.pt"

st.set_page_config(page_title="FantasyID research demo", layout="centered")
st.title("ID Document Tampering Detection")
st.caption("Research prototype using the FantasyID dataset")

st.warning(
    "Research demo only. Test results show weak detection of text attacks "
    "and false alarms on genuine images. Do not use for real identity checks."
)


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model = model.to(device)
    model.eval()

    return model, device


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model, device = load_model()
st.caption(f"Running on: {device}")

uploaded_file = st.file_uploader(
    "Upload a FantasyID sample image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image")

    image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        attack_probability = torch.softmax(model(image_tensor), dim=1)[0, 1].item()

    st.metric("Estimated manipulation probability", f"{attack_probability:.1%}")
    st.progress(int(attack_probability * 100))

    if attack_probability >= 0.5:
        st.warning("Model prediction: possible manipulation")
    else:
        st.info("Model prediction: likely genuine")