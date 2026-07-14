"""
FER2013 Emotion Recognition - Streamlit Web App
================================================
Upload any face image to predict emotion probabilities
across 7 classes using the trained ResNet18 model.
Includes one-click PDF report download.

Usage:
  streamlit run app.py
"""
import io
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
    KeepTogether,
)
from reportlab.platypus.flowables import HRFlowable

# ============================================================
# Constants (must match training script)
# ============================================================
EMOTION_CLASSES = [
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
]
EMOTION_EMOJI = {
    "angry": "😠", "disgust": "🤢", "fear": "😨",
    "happy": "😊", "neutral": "😐", "sad": "😢", "surprise": "😲",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_PATH = Path(__file__).parent / "checkpoints" / "best_model.pth"
IMG_SIZE = 224

# Page config
st.set_page_config(
    page_title="FER2013 Emotion Recognition",
    page_icon="😊",
    layout="centered",
)


# ============================================================
# Model loading (cached)
# ============================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        st.stop()

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, 7),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return model, device, checkpoint


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ============================================================
# Inference
# ============================================================
def predict(model, image, device, transform):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
    return sorted(zip(EMOTION_CLASSES, probs), key=lambda x: x[1], reverse=True)


# ============================================================
# PDF Report Generator
# ============================================================
def _make_bar_chart_image(results):
    """Render a bar chart of emotion probabilities to a BytesIO buffer."""
    labels = [r[0] for r in results]
    values = [r[1] for r in results]

    # Color each bar: highlight the top bar
    bar_colors = ["#4472C4" if i == 0 else "#A0B4D7" for i in range(len(results))]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.barh(labels, values, color=bar_colors, edgecolor="white", height=0.6)
    ax.set_xlabel("Probability", fontsize=9)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%", va="center", fontsize=9, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf(image, results, uploaded_filename):
    """Generate a PDF report from prediction results."""
    buf = io.BytesIO()

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
    )
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Title"],
        fontSize=20, spaceAfter=6, textColor=colors.HexColor("#333333"),
    )
    subtitle_style = ParagraphStyle(
        "SubTitle", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#888888"), spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "Heading2", parent=styles["Heading2"],
        fontSize=14, spaceBefore=16, spaceAfter=8,
        textColor=colors.HexColor("#333333"),
    )
    cell_style = ParagraphStyle(
        "Cell", parent=styles["Normal"],
        fontSize=9, leading=13,
    )

    elements = []

    # --- Title ---
    elements.append(Paragraph("FER2013 Emotion Recognition Report", title_style))
    elements.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
        f"File: {uploaded_filename}",
        subtitle_style,
    ))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CCCCCC")))
    elements.append(Spacer(1, 8*mm))

    # --- Image + Top Result side by side ---
    # Save uploaded image to buffer for PDF embedding
    img_buf = io.BytesIO()
    image.save(img_buf, format="PNG")
    img_buf.seek(0)
    pil_img = RLImage(img_buf, width=5*cm, height=5*cm)

    top_emotion, top_prob = results[0]
    result_text = Paragraph(
        f"<b>Top Prediction:</b> {top_emotion.upper()}<br/>"
        f"<b>Confidence:</b> {top_prob*100:.1f}%<br/>"
        f"<br/>"
        f"<b>Model:</b> ResNet18 (FER2013)<br/>"
        f"<b>Val Accuracy:</b> 69.11%",
        cell_style,
    )

    img_table = Table([[pil_img, result_text]], colWidths=[6*cm, 10*cm])
    img_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (1, 0), (1, 0), 15),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(img_table)
    elements.append(Spacer(1, 8*mm))

    # --- Probability Table ---
    elements.append(Paragraph("Prediction Results", heading_style))

    table_data = [["Rank", "Emotion", "Probability"]]
    for rank, (emo, prob) in enumerate(results, 1):
        table_data.append([str(rank), emo.capitalize(), f"{prob*100:.2f}%"])

    table = Table(table_data, colWidths=[2*cm, 4*cm, 4*cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (2, 0), (2, -1), "RIGHT"),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#E8EDF5")),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#F5F6FA")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 10*mm))

    # --- Bar Chart ---
    elements.append(Paragraph("Probability Distribution", heading_style))
    chart_buf = _make_bar_chart_image(results)
    chart_img = RLImage(chart_buf, width=16*cm, height=7*cm)
    elements.append(chart_img)
    elements.append(Spacer(1, 10*mm))

    # --- Footer ---
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CCCCCC")))
    elements.append(Paragraph(
        "This report was generated automatically using a ResNet18 model "
        "trained on the FER2013 facial expression dataset. "
        "Predictions are probabilistic and may vary with image quality, "
        "lighting, and face orientation.",
        ParagraphStyle("Footer", parent=styles["Normal"],
                       fontSize=7, textColor=colors.HexColor("#AAAAAA")),
    ))

    doc.build(elements)
    buf.seek(0)
    return buf


# ============================================================
# UI
# ============================================================
def main():
    # Title
    st.title("FER2013 Emotion Recognition")
    st.markdown("Upload a face image — the model predicts emotion probabilities "
                "across **7 classes** using a ResNet18 trained on FER2013.")
    st.divider()

    # Load model (once, cached)
    with st.spinner("Loading model..."):
        model, device, checkpoint = load_model()
    transform = get_transform()

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, PNG, BMP, GIF...)",
        type=["jpg", "jpeg", "png", "bmp", "gif", "webp"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        col_img, col_chart = st.columns([1, 1])

        with col_img:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)
            w, h = image.size
            st.caption(f"Original: {w}x{h} px → resized to {IMG_SIZE}x{IMG_SIZE}")

        with st.spinner("Predicting..."):
            results = predict(model, image, device, transform)

        top_emotion, top_prob = results[0]

        with col_chart:
            st.subheader("Prediction")
            emoji = EMOTION_EMOJI.get(top_emotion, "")
            st.markdown(
                f"<div style='text-align:center; padding:20px; border-radius:10px; "
                f"background:linear-gradient(135deg, #667eea, #764ba2); color:white;'>"
                f"<div style='font-size:60px;'>{emoji}</div>"
                f"<div style='font-size:28px; font-weight:bold;'>{top_emotion.upper()}</div>"
                f"<div style='font-size:36px; font-weight:bold;'>{top_prob*100:.1f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Bar chart
        st.subheader("Emotion Probabilities")
        labels = [r[0] for r in results]
        values = [r[1] for r in results]
        df = pd.DataFrame({"emotion": labels, "probability": values}).set_index("emotion")
        st.bar_chart(df, use_container_width=True)

        # Top-3
        st.subheader("Top-3 Predictions")
        cols = st.columns(3)
        for i, (col, (emo, prob)) in enumerate(zip(cols, results[:3])):
            rank = ["🥇", "🥈", "🥉"][i]
            with col:
                st.metric(label=f"{rank} {emo}", value=f"{prob*100:.1f}%")

        # Full table (expandable)
        with st.expander("Full probability table"):
            rows = [{"Rank": i, "Emotion": r[0], "Probability": f"{r[1]*100:.2f}%"}
                    for i, r in enumerate(results, 1)]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        st.divider()

        # --- PDF Download Button ---
        with st.spinner("Generating PDF report..."):
            pdf_buf = generate_pdf(image, results, uploaded_file.name)

        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_buf,
            file_name=f"emotion_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.caption("Click to download a professional PDF report with image, "
                   "prediction results, and probability chart.")

        st.divider()
        st.caption("Model: ResNet18 (transfer learning, FER2013) | "
                   f"Best Val Acc: {checkpoint['val_acc']*100:.2f}% | "
                   "Predictions are probabilistic — results may vary with image quality.")


if __name__ == "__main__":
    main()
