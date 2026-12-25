
import json
import uuid
import hashlib
from pathlib import Path
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as ReportImage,
    PageBreak
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

APP_TITLE = "AI-Based Skin Lesion Classification"

MODEL_PATH = Path("models/mobilenet_v2_tempered_finetuned_best.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

IMAGE_SIZE = (160, 160)

MODEL_NAME = "MobileNetV2"
MODEL_VERSION = "MobileNetV2-Tempered-Finetuned-v1.0"
DATASET_NAME = "HAM10000"

MIN_IMAGE_DIMENSION = 256
BLUR_THRESHOLD = 50
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 220
MIN_CONTRAST = 20


# =========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🔬",
    layout="wide"
)


# =========================================================
# 3. LOAD MODEL AND CLASS NAMES
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    return model


@st.cache_data
def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)

    return class_names


# =========================================================
# 4. IMAGE QUALITY ASSESSMENT
# =========================================================

def assess_image_quality(image):

    image_array = np.array(image.convert("RGB"))

    height, width = image_array.shape[:2]

    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    blur_score = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    brightness = float(np.mean(gray))

    contrast = float(np.std(gray))

    issues = []

    if min(width, height) < MIN_IMAGE_DIMENSION:
        issues.append("Image resolution is low.")

    if blur_score < BLUR_THRESHOLD:
        issues.append("Image may be blurry.")

    if brightness < MIN_BRIGHTNESS:
        issues.append("Image may be too dark.")

    if brightness > MAX_BRIGHTNESS:
        issues.append("Image may be overexposed.")

    if contrast < MIN_CONTRAST:
        issues.append("Image contrast is low.")

    return {
        "width": width,
        "height": height,
        "blur_score": blur_score,
        "brightness": brightness,
        "contrast": contrast,
        "issues": issues
    }


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# 6. GRAD-CAM
# =========================================================

def find_backbone(model):
    """Return the nested MobileNetV2 feature extractor."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer

    raise ValueError(
        "MobileNetV2 backbone was not found. Check the model architecture."
    )


def generate_gradcam(model, image_array, original_image):
    """Generate Grad-CAM using the actual nested model architecture."""

    backbone = find_backbone(model)

    # MobileNetV2's final convolutional activation layer.
    try:
        last_conv_layer = backbone.get_layer("out_relu")
    except ValueError:
        # Fallback for a MobileNetV2 variant with a different final layer name.
        candidate_layers = [
            layer for layer in backbone.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]
        if not candidate_layers:
            raise ValueError("No convolutional layer was found in MobileNetV2.")
        last_conv_layer = candidate_layers[-1]

    # The augmentation layer is outside the MobileNetV2 backbone.
    augmentation_layer = model.get_layer("data_augmentation")

    # This submodel maps a MobileNetV2 input to the selected conv maps
    # and the backbone output. Calling it below creates a connected graph.
    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[last_conv_layer.output, backbone.output],
        name="gradcam_feature_model"
    )

    with tf.GradientTape() as tape:
        augmented_input = augmentation_layer(
            tf.convert_to_tensor(image_array, dtype=tf.float32),
            training=False
        )

        feature_maps, backbone_output = feature_model(
            augmented_input,
            training=False
        )

        # Run the original classification head after MobileNetV2.
        x = backbone_output
        backbone_index = model.layers.index(backbone)

        for layer in model.layers[backbone_index + 1:]:
            x = layer(x, training=False)

        predictions = x
        predicted_index = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(class_score, feature_maps)

    if gradients is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated. "
            "The selected convolutional layer is not connected to the output."
        )

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    feature_maps = feature_maps[0]

    heatmap = tf.reduce_sum(
        feature_maps * pooled_gradients,
        axis=-1
    )
    heatmap = tf.maximum(heatmap, 0)

    heatmap_max = tf.reduce_max(heatmap)
    heatmap = heatmap / (heatmap_max + tf.keras.backend.epsilon())
    heatmap = heatmap.numpy()

    # Resize to the uploaded image dimensions.
    original_array = np.array(original_image.convert("RGB"))
    height, width = original_array.shape[:2]

    heatmap = cv2.resize(heatmap, (width, height))
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0, 1))

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )
    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return colored_heatmap, overlay


# =========================================================
# 7. PREDICTION
# =========================================================

def predict_image(model, image, class_names):

    image_array = preprocess_image(image)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = class_names[predicted_index]

    model_score = float(
        predictions[predicted_index]
    )

    class_scores = {
        class_names[i]: float(predictions[i])
        for i in range(len(class_names))
    }

    return {
        "predicted_class": predicted_class,
        "model_score": model_score,
        "class_scores": class_scores,
        "predictions": predictions
    }


# =========================================================
# 8. IMAGE TO REPORTLAB IMAGE
# =========================================================

def convert_image_for_pdf(image, max_width=52 * mm, max_height=52 * mm):
    """Convert a NumPy RGB image to a proportionally sized ReportLab image."""
    image_buffer = BytesIO()
    pil_image = Image.fromarray(np.uint8(image)).convert("RGB")
    pil_image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    source_width, source_height = pil_image.size
    scale = min(
        max_width / source_width,
        max_height / source_height
    )

    return ReportImage(
        image_buffer,
        width=source_width * scale,
        height=source_height * scale
    )


# =========================================================
# 9. GENERATE PROFESSIONAL PDF REPORT
# =========================================================

def generate_pdf_report(result):
    """Create a polished, two-page research report PDF."""

    buffer = BytesIO()

    navy = colors.HexColor("#142B4A")
    blue = colors.HexColor("#1F4E79")
    teal = colors.HexColor("#0F8B8D")
    pale_blue = colors.HexColor("#EEF4FA")
    pale_teal = colors.HexColor("#EAF6F5")
    light_gray = colors.HexColor("#F4F6F8")
    mid_gray = colors.HexColor("#667085")
    dark_text = colors.HexColor("#263445")
    border = colors.HexColor("#D8E0E8")
    warning_bg = colors.HexColor("#FFF6E5")
    warning_text = colors.HexColor("#805500")

    page_width, page_height = A4
    left_margin = 17 * mm
    right_margin = 17 * mm
    top_margin = 24 * mm
    bottom_margin = 19 * mm

    def draw_page_chrome(canvas, doc):
        canvas.saveState()

        # Slim brand strip and running header.
        canvas.setFillColor(navy)
        canvas.rect(0, page_height - 7 * mm, page_width, 7 * mm, fill=1, stroke=0)
        canvas.setFillColor(teal)
        canvas.rect(0, page_height - 7 * mm, 42 * mm, 7 * mm, fill=1, stroke=0)

        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(navy)
        canvas.drawString(left_margin, page_height - 14 * mm, "SKIN LESION AI  /  RESEARCH REPORT")

        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(mid_gray)
        canvas.drawRightString(page_width - right_margin, page_height - 14 * mm, result["report_id"])

        # Footer divider, disclaimer reminder, and page count.
        canvas.setStrokeColor(border)
        canvas.setLineWidth(0.5)
        canvas.line(left_margin, 13 * mm, page_width - right_margin, 13 * mm)

        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(mid_gray)
        canvas.drawString(left_margin, 8.5 * mm, "Educational and research prototype - not for clinical decision-making")
        canvas.drawRightString(page_width - right_margin, 8.5 * mm, f"Page {doc.page}")

        canvas.restoreState()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=right_margin,
        leftMargin=left_margin,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title="AI-Based Skin Lesion Classification - Research Report",
        author="AI Skin Lesion Classification Research Prototype",
        subject="HAM10000 MobileNetV2 experimental image analysis"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitlePro",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        alignment=TA_LEFT,
        textColor=navy,
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitlePro",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=mid_gray,
        spaceAfter=8
    )

    section_style = ParagraphStyle(
        "SectionPro",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        textColor=navy,
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "BodyPro",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=dark_text
    )

    small_style = ParagraphStyle(
        "SmallPro",
        parent=body_style,
        fontSize=7,
        leading=9,
        textColor=mid_gray
    )

    table_cell_style = ParagraphStyle(
        "TableCellPro",
        parent=body_style,
        fontSize=7.8,
        leading=10
    )

    table_header_style = ParagraphStyle(
        "TableHeaderPro",
        parent=table_cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white
    )

    story = []
    report_id = escape(str(result["report_id"]))
    report_date = escape(str(result["report_date"]))
    filename = escape(str(result["filename"]))
    predicted_class = escape(str(result["predicted_class"]).upper())
    score_percent = result["model_score"] * 100
    quality = result["quality"]

    # -----------------------------------------------------
    # PAGE 1 - Summary and metrics
    # -----------------------------------------------------

    story.append(Paragraph("AI-Based Skin Lesion Classification", title_style))
    story.append(Paragraph("HAM10000 dataset | MobileNetV2 experimental analysis", subtitle_style))

    metadata_data = [
        [
            Paragraph("<b>REPORT ID</b><br/>" + report_id, body_style),
            Paragraph("<b>GENERATED</b><br/>" + report_date, body_style),
        ],
        [
            Paragraph("<b>IMAGE FILE</b><br/>" + filename, body_style),
            Paragraph("<b>MODEL VERSION</b><br/>" + escape(MODEL_VERSION), body_style),
        ]
    ]

    metadata_table = Table(
        metadata_data,
        colWidths=[(page_width - left_margin - right_margin) * 0.50] * 2
    )
    metadata_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), light_gray),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(metadata_table)

    story.append(Paragraph("1. Prediction summary", section_style))

    hero_label_style = ParagraphStyle(
        "HeroLabelPro",
        parent=body_style,
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        textColor=mid_gray
    )
    hero_value_style = ParagraphStyle(
        "HeroValuePro",
        parent=body_style,
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=22,
        textColor=navy
    )
    hero_score_style = ParagraphStyle(
        "HeroScorePro",
        parent=hero_value_style,
        textColor=teal
    )

    result_panel = Table(
        [
            [
                Paragraph("PREDICTED CLASS", hero_label_style),
                Paragraph("MODEL SCORE", hero_label_style),
            ],
            [
                Paragraph(predicted_class, hero_value_style),
                Paragraph(f"{score_percent:.2f}%", hero_score_style),
            ],
        ],
        colWidths=[(page_width - left_margin - right_margin) * 0.50] * 2
    )
    result_panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), pale_teal),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#B8DEDA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(result_panel)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The model score is a softmax output and is not a calibrated probability of disease.",
        small_style
    ))

    story.append(Paragraph("2. Class-wise model scores", section_style))

    score_data = [[
        Paragraph("<b>CLASS</b>", table_header_style),
        Paragraph("<b>MODEL SCORE</b>", table_header_style),
        Paragraph("<b>RELATIVE SCORE</b>", table_header_style)
    ]]

    for class_name, score in result["class_scores"].items():
        score_data.append([
            Paragraph(escape(str(class_name)).upper(), table_cell_style),
            Paragraph(f"{score * 100:.2f}%", table_cell_style),
            Paragraph("<font color='#0F8B8D'>" + "&#9646;" * max(1, int(score * 20)) + "</font>", table_cell_style)
        ])

    score_table = Table(
        score_data,
        colWidths=[45 * mm, 45 * mm, page_width - left_margin - right_margin - 90 * mm],
        repeatRows=1
    )
    score_table_style = [
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row in range(1, len(score_data)):
        score_table_style.append(("BACKGROUND", (0, row), (-1, row), colors.white if row % 2 else light_gray))
    score_table.setStyle(TableStyle(score_table_style))
    story.append(score_table)

    story.append(Paragraph("3. Image quality assessment", section_style))

    quality_data = [
        [Paragraph("<b>MEASUREMENT</b>", table_header_style), Paragraph("<b>VALUE</b>", table_header_style)],
        [Paragraph("Image dimensions", table_cell_style), Paragraph(f'{quality["width"]} × {quality["height"]} px', table_cell_style)],
        [Paragraph("Blur score (Laplacian variance)", table_cell_style), Paragraph(f'{quality["blur_score"]:.2f}', table_cell_style)],
        [Paragraph("Brightness", table_cell_style), Paragraph(f'{quality["brightness"]:.2f}', table_cell_style)],
        [Paragraph("Contrast", table_cell_style), Paragraph(f'{quality["contrast"]:.2f}', table_cell_style)],
    ]

    quality_table = Table(
        quality_data,
        colWidths=[95 * mm, page_width - left_margin - right_margin - 95 * mm],
        repeatRows=1
    )
    quality_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_gray]),
        ("GRID", (0, 0), (-1, -1), 0.35, border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(quality_table)

    if quality["issues"]:
        warning_text = "<b>Image quality warnings:</b> " + " ".join(
            escape(str(issue)) for issue in quality["issues"]
        )
        warning_panel = Table([[Paragraph(warning_text, body_style)]], colWidths=[page_width - left_margin - right_margin])
        warning_panel.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), warning_bg),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#E8C979")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(Spacer(1, 5))
        story.append(warning_panel)
    else:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "<font color='#0F766E'><b>Technical check:</b></font> No major issues detected by the basic image-quality heuristics.",
            small_style
        ))

    # -----------------------------------------------------
    # PAGE 2 - Visual explanation and disclaimer
    # -----------------------------------------------------

    story.append(PageBreak())
    story.append(Paragraph("Visual analysis", title_style))
    story.append(Paragraph(
        "Original dermoscopic image and approximate Grad-CAM model visualization",
        subtitle_style
    ))
    story.append(Paragraph("4. Image and Grad-CAM visualization", section_style))

    original = convert_image_for_pdf(result["original_image"], 52 * mm, 62 * mm)
    heatmap = convert_image_for_pdf(result["heatmap"], 52 * mm, 62 * mm)
    overlay = convert_image_for_pdf(result["overlay"], 52 * mm, 62 * mm)

    image_labels = [
        Paragraph("<b>ORIGINAL IMAGE</b>", small_style),
        Paragraph("<b>GRAD-CAM HEATMAP</b>", small_style),
        Paragraph("<b>GRAD-CAM OVERLAY</b>", small_style),
    ]

    image_table = Table(
        [[original, heatmap, overlay], image_labels],
        colWidths=[(page_width - left_margin - right_margin) / 3] * 3
    )
    image_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), light_gray),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, border),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(image_table)
    story.append(Spacer(1, 8))

    explanation_panel = Table([[
        Paragraph(
            "<b>How to read this visualization</b><br/>"
            "The heatmap indicates image regions that influenced the model's output. "
            "It is an approximate explanation of model behaviour, not a lesion boundary, "
            "segmentation mask, or proof that a highlighted region is medically relevant.",
            body_style
        )
    ]], colWidths=[page_width - left_margin - right_margin])
    explanation_panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), pale_blue),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#C9D8E8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(explanation_panel)

    story.append(Paragraph("5. Research disclaimer", section_style))

    disclaimer_text = (
        "This report contains an experimental AI model prediction for research and educational purposes only. "
        "The model score is a softmax output and is not a calibrated probability of disease. This application "
        "has not been clinically validated and must not be used for medical diagnosis, treatment, or medical "
        "decision-making. Grad-CAM is an approximate model explanation and does not prove medical relevance "
        "of highlighted regions. The model was developed using the HAM10000 dataset and is intended for "
        "dermoscopic-image research; results from other image types may not be reliable."
    )

    disclaimer_panel = Table(
        [[Paragraph(disclaimer_text, body_style)]],
        colWidths=[page_width - left_margin - right_margin]
    )
    disclaimer_panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), warning_bg),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#E8C979")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(disclaimer_panel)
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "AI Skin Lesion Classification  |  HAM10000 Research Prototype  |  " + escape(MODEL_VERSION),
        ParagraphStyle(
            "ClosingNotePro",
            parent=small_style,
            alignment=TA_CENTER,
            textColor=mid_gray
        )
    ))

    document.build(
        story,
        onFirstPage=draw_page_chrome,
        onLaterPages=draw_page_chrome
    )

    buffer.seek(0)
    return buffer


# =========================================================
# 10. CHARCOAL & MINT UI
# =========================================================

def apply_custom_styles():
    st.markdown(
        """
        <style>
        :root {
            --charcoal: #222B31;
            --mint: #5AC7A5;
            --mint-dark: #25866B;
            --page: #F2F5F4;
            --ink: #202C2A;
            --muted: #71817C;
            --border: #E1E9E5;
        }

        .stApp {
            background: var(--page);
            color: var(--ink);
        }

        [data-testid="stHeader"] {
            background: rgba(242,245,244,0.92);
        }

        [data-testid="stSidebar"] {
            background: var(--charcoal);
        }
        [data-testid="stSidebar"] * {
            color: #F4FAF7;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #C0D0CA;
        }

        .brand-block {
            padding: 8px 4px 24px 4px;
            border-bottom: 1px solid rgba(255,255,255,.12);
            margin-bottom: 22px;
        }
        .brand-name {
            font-size: 23px;
            font-weight: 800;
            letter-spacing: -.8px;
            color: #FFFFFF;
        }
        .brand-name span { color: var(--mint); }
        .brand-sub {
            color: #B8C9C2;
            font-size: 11px;
            margin-top: 5px;
            letter-spacing: .8px;
            text-transform: uppercase;
        }

        .page-kicker {
            color: var(--mint-dark);
            text-transform: uppercase;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 1.5px;
            margin-bottom: 5px;
        }
        .page-title {
            color: var(--ink);
            font-size: 31px;
            font-weight: 800;
            letter-spacing: -1px;
            margin: 0 0 5px 0;
        }
        .page-subtitle {
            color: var(--muted);
            font-size: 14px;
            margin-bottom: 22px;
        }

        .hero-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 23px 25px;
            margin: 10px 0 18px 0;
            box-shadow: 0 5px 18px rgba(31,55,45,.035);
        }
        .hero-card h2 {
            color: var(--ink);
            font-size: 23px;
            margin: 0 0 7px 0;
            letter-spacing: -.5px;
        }
        .hero-card p {
            color: var(--muted);
            margin: 0 0 14px 0;
            font-size: 13px;
        }
        .tag-row { display: flex; flex-wrap: wrap; gap: 7px; }
        .tag {
            display: inline-block;
            background: #E4F5EF;
            color: #25866B;
            border-radius: 6px;
            padding: 6px 9px;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: .4px;
        }

        .section-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 19px;
            margin-bottom: 14px;
        }
        .section-heading {
            color: var(--ink);
            font-size: 16px;
            font-weight: 750;
            margin-bottom: 4px;
        }
        .section-caption {
            color: var(--muted);
            font-size: 12px;
            margin-bottom: 14px;
        }
        .metric-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 15px 16px;
            min-height: 82px;
        }
        .metric-value {
            color: var(--mint-dark);
            font-size: 19px;
            font-weight: 800;
            margin-bottom: 3px;
        }
        .metric-label {
            color: var(--muted);
            font-size: 11px;
        }
        .notice-card {
            background: #EAF5F0;
            border: 1px solid #CDE8DB;
            border-radius: 11px;
            padding: 12px 14px;
            color: #426B58;
            font-size: 12px;
            line-height: 1.55;
            margin: 12px 0;
        }
        .warning-card {
            background: #FFF7E8;
            border: 1px solid #F0D9A8;
            border-radius: 11px;
            padding: 12px 14px;
            color: #76551C;
            font-size: 12px;
            line-height: 1.55;
            margin: 12px 0;
        }
        .step-row {
            display: flex;
            gap: 10px;
            margin: 13px 0;
            align-items: flex-start;
        }
        .step-number {
            background: #E4F5EF;
            color: #25866B;
            border-radius: 8px;
            min-width: 27px;
            height: 27px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 800;
        }
        .step-title { color: var(--ink); font-size: 12px; font-weight: 750; }
        .step-desc { color: var(--muted); font-size: 11px; margin-top: 3px; }

        [data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            border-radius: 9px;
            min-height: 39px;
            padding: 7px 12px;
            margin: 3px 0;
            font-size: 13px;
            font-weight: 600;
            background: transparent;
            color: #C5D2CC;
            border: 1px solid transparent;
            box-shadow: none;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background: rgba(90,199,165,.13);
            color: #FFFFFF;
            border-color: rgba(90,199,165,.25);
        }
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: #25866B;
            color: #FFFFFF;
            border-color: #25866B;
        }
        [data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {
            background: #1D7059;
            border-color: #1D7059;
        }
        .page-kicker {
            color: #25866B !important;
            opacity: 1 !important;
            font-weight: 800;
        }
        .page-title {
            color: #202C2A !important;
            opacity: 1 !important;
            line-height: 1.2;
        }
        [data-testid="stHeader"] { z-index: 1000; }
        [data-testid="stMainBlockContainer"] {
            max-width: 1320px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }

        div.stButton > button[kind="primary"],
        div.stDownloadButton > button {
            background: var(--mint-dark);
            color: white;
            border: 1px solid var(--mint-dark);
            border-radius: 9px;
            padding: 9px 17px;
            font-weight: 700;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button:hover {
            background: #1D7059;
            border-color: #1D7059;
            color: white;
        }
        [data-testid="stFileUploader"] {
            background: #EAF5F0;
            border: 1.5px dashed #77B99D;
            border-radius: 12px;
            padding: 8px;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid var(--border);
            padding: 12px 14px;
            border-radius: 11px;
        }
        [data-testid="stMetricValue"] { color: #25866B; }
        h1, h2, h3 { color: var(--ink); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title, caption=None):
    caption_html = f'<div class="section-caption">{caption}</div>' if caption else ""
    st.markdown(
        f'<div class="section-heading">{title}</div>{caption_html}',
        unsafe_allow_html=True,
    )


# =========================================================
# 11. MAIN APPLICATION
# =========================================================

def main():
    apply_custom_styles()

    # Sidebar navigation and project identity
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-block">
                <div class="brand-name">Derma<span>Lens</span> AI</div>
                <div class="brand-sub">Research platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if "active_page" not in st.session_state:
            st.session_state.active_page = "Overview"
        if "requested_page" in st.session_state:
            st.session_state.active_page = st.session_state.pop("requested_page")

        st.markdown(
            '<div style="font-size:10px;letter-spacing:1.5px;color:#91A69D;'
            'font-weight:700;margin:0 0 10px 5px;">WORKSPACE</div>',
            unsafe_allow_html=True,
        )
        page_options = [
            ("Overview", "◈", "Overview"),
            ("New analysis", "＋", "New analysis"),
            ("Model information", "▤", "Model information"),
            ("About project", "ⓘ", "About project"),
        ]
        for page_key, icon, label in page_options:
            active = st.session_state.active_page == page_key
            if st.button(
                f"{icon}   {label}",
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state.active_page = page_key
                st.rerun()
        page = st.session_state.active_page
        st.markdown("---")
        st.markdown("<div style=\"height:26px\"></div>", unsafe_allow_html=True)
        st.caption("RESEARCH ENVIRONMENT")
        st.caption("HAM10000 · MobileNetV2")
        st.caption("Educational use only")

    # Load model once and retain the original model/prediction pipeline.
    try:
        model = load_model()
        class_names = load_class_names()
    except Exception as error:
        st.error(f"Could not load model or class names: {error}")
        st.info(
            "Check that the model and class_names.json files are present "
            "inside the project's models folder."
        )
        st.stop()

    st.markdown('<div class="page-kicker">Research workspace</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">DermaLens AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">AI-assisted dermoscopic image classification research prototype</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-card">
            <h2>Skin lesion analysis</h2>
            <p>Explore an experimental image-classification workflow powered by a MobileNetV2 model.</p>
            <div class="tag-row">
                <span class="tag">HAM10000 DATASET</span>
                <span class="tag">MOBILENETV2</span>
                <span class="tag">7 CLASS MODEL</span>
                <span class="tag">RESEARCH PROTOTYPE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Overview":
        left, right = st.columns([1.25, 0.75], gap="large")
        with left:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            render_section_heading("Start a new analysis", "Upload a dermoscopic image to begin.")
            st.markdown(
                """
                <div class="notice-card">
                    <b>Image requirements</b><br>
                    Use a clear dermoscopic image in JPG, JPEG or PNG format.
                    This model was developed using dermoscopic images.
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Go to image analysis", type="primary", use_container_width=True):
                st.session_state["requested_page"] = "New analysis"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            render_section_heading("How it works", "A simple three-step workflow")
            st.markdown(
                """
                <div class="step-row"><div class="step-number">01</div><div><div class="step-title">Upload image</div><div class="step-desc">Select a dermoscopic image.</div></div></div>
                <div class="step-row"><div class="step-number">02</div><div><div class="step-title">AI classification</div><div class="step-desc">The model evaluates seven lesion classes.</div></div></div>
                <div class="step-row"><div class="step-number">03</div><div><div class="step-title">Review report</div><div class="step-desc">Inspect scores and Grad-CAM visualisation.</div></div></div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown('<div class="metric-card"><div class="metric-value">MobileNetV2</div><div class="metric-label">Model architecture</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric-card"><div class="metric-value">HAM10000</div><div class="metric-label">Training dataset</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown('<div class="metric-card"><div class="metric-value">07</div><div class="metric-label">Output classes</div></div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="warning-card">
                <b>Research-use notice:</b> This is an experimental educational prototype.
                It is not clinically validated and must not be used for diagnosis,
                treatment, or medical decision-making.
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif page == "New analysis":
        render_section_heading("New image analysis", "Upload a dermoscopic image and run the experimental model.")
        uploaded_file = st.file_uploader(
            "Upload dermoscopic image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG and PNG.",
        )

        if uploaded_file is not None:
            try:
                image_bytes = uploaded_file.getvalue()
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                image = Image.open(BytesIO(image_bytes)).convert("RGB")

                image_col, details_col = st.columns([1, 1], gap="large")
                with image_col:
                    st.image(image, caption=uploaded_file.name, use_container_width=True)
                with details_col:
                    st.markdown('<div class="section-card">', unsafe_allow_html=True)
                    render_section_heading("Image details")
                    st.write(f"**Filename:** {uploaded_file.name}")
                    st.write(f"**Dimensions:** {image.width} × {image.height} px")
                    st.write(f"**Format:** {uploaded_file.type or 'Image'}")
                    st.markdown(
                        '<div class="notice-card">Only dermoscopic images are within the intended research scope of this model.</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

                if st.button("Run image analysis", type="primary", use_container_width=True):
                    with st.spinner("Analysing image. Please wait..."):
                        quality = assess_image_quality(image)
                        prediction = predict_image(model, image, class_names)
                        heatmap, overlay = generate_gradcam(
                            model,
                            preprocess_image(image),
                            image,
                        )

                        report_id = (
                            "HAM-"
                            + datetime.now().strftime("%Y%m%d")
                            + "-"
                            + uuid.uuid4().hex[:8].upper()
                        )
                        report_date = datetime.now().strftime("%d %B %Y, %I:%M %p")

                        result = {
                            **prediction,
                            "quality": quality,
                            "heatmap": heatmap,
                            "overlay": overlay,
                            "original_image": np.array(image),
                            "filename": uploaded_file.name,
                            "file_hash": image_hash,
                            "report_id": report_id,
                            "report_date": report_date,
                        }

                        st.session_state.analysis_result = result
                        pdf_buffer = generate_pdf_report(result)
                        st.session_state.analysis_pdf = pdf_buffer.getvalue()
                        st.success("Image analysis completed successfully.")

            except Exception as error:
                st.error(f"Analysis failed: {error}")
                st.exception(error)

        if "analysis_result" in st.session_state:
            result = st.session_state.analysis_result
            st.divider()
            render_section_heading("Analysis results", "Experimental model output — not a medical diagnosis.")

            r1, r2 = st.columns(2)
            r1.metric("Predicted class", result["predicted_class"])
            r2.metric("Model score", f'{result["model_score"] * 100:.2f}%')
            st.caption(
                "The model score is a softmax output, not a calibrated probability of disease."
            )

            st.markdown("#### Class-wise model scores")
            score_data = {
                "Class": list(result["class_scores"].keys()),
                "Model Score (%)": [
                    round(score * 100, 2)
                    for score in result["class_scores"].values()
                ],
            }
            st.dataframe(score_data, use_container_width=True, hide_index=True)

            st.markdown("#### Image quality assessment")
            quality = result["quality"]
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Resolution", f'{quality["width"]} × {quality["height"]}')
            q2.metric("Blur score", f'{quality["blur_score"]:.2f}')
            q3.metric("Brightness", f'{quality["brightness"]:.2f}')
            q4.metric("Contrast", f'{quality["contrast"]:.2f}')

            if quality["issues"]:
                for issue in quality["issues"]:
                    st.warning(issue)
            else:
                st.success(
                    "No major issues detected by the basic technical quality checks."
                )

            st.markdown("#### Grad-CAM visualisation")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(result["original_image"], caption="Original image", use_container_width=True)
            with c2:
                st.image(result["heatmap"], caption="Grad-CAM heatmap", use_container_width=True)
            with c3:
                st.image(result["overlay"], caption="Grad-CAM overlay", use_container_width=True)

            st.markdown(
                """
                <div class="notice-card">
                    <b>How to read Grad-CAM:</b> The heatmap shows image regions that influenced
                    the model output. It is an approximate explanation, not a lesion boundary,
                    segmentation mask, or proof of medical relevance.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Research report")
            st.write(f'**Report ID:** {result["report_id"]}')
            st.write(f'**Model version:** {MODEL_VERSION}')
            st.write(f'**Generated:** {result["report_date"]}')
            st.download_button(
                label="Download PDF research report",
                data=st.session_state.analysis_pdf,
                file_name=f'{result["report_id"]}_analysis_report.pdf',
                mime="application/pdf",
                use_container_width=True,
            )

            st.markdown(
                """
                <div class="warning-card">
                    <b>Important:</b> This application has not been clinically validated.
                    Do not use its output for diagnosis, treatment, or medical decisions.
                </div>
                """,
                unsafe_allow_html=True,
            )

    elif page == "Model information":
        render_section_heading("Model information", "Technical details of the current experimental model.")
        info_left, info_right = st.columns(2)
        with info_left:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.write(f"**Architecture:** {MODEL_NAME}")
            st.write(f"**Model version:** {MODEL_VERSION}")
            st.write(f"**Input size:** {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} pixels")
            st.write(f"**Number of output classes:** {len(class_names)}")
            st.markdown("</div>", unsafe_allow_html=True)
        with info_right:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.write(f"**Dataset:** {DATASET_NAME}")
            st.write("**Input type:** Dermoscopic images")
            st.write("**Visual explanation:** Grad-CAM")
            st.write("**Report format:** PDF")
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="warning-card">
                Model outputs are experimental. Softmax scores are not calibrated disease
                probabilities, and the system is not clinically validated.
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif page == "About project":
        render_section_heading("About DermaLens AI", "An educational biomedical AI research prototype.")
        st.markdown(
            """
            <div class="section-card">
                <p><b>DermaLens AI</b> is an experimental skin-lesion image classification
                application developed using the HAM10000 dermoscopic image dataset and a
                MobileNetV2-based deep-learning model.</p>
                <p>The application provides model scores, basic image-quality checks,
                Grad-CAM visualisation, and a downloadable PDF research report.</p>
                <p>It is intended for research and educational demonstration only.</p>
            </div>
            <div class="warning-card">
                This prototype is not a medical device, has not been clinically validated,
                and must not be used for diagnosis or treatment decisions.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# 12. RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    main()
