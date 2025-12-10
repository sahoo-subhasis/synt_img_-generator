"""
Streamlit demo app (improved)
- Upload an image or pick one from synth_output
- Preprocess image then run OCR (pytesseract preferred, EasyOCR fallback)
- Show raw OCR and parsed MRP/Expiry/Batch with improved parsing
"""

import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
import csv
import re

# Tesseract path for Windows (uncomment and edit if required)
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
    try:
        _ = pytesseract.get_tesseract_version()
    except Exception:
        TESSERACT_AVAILABLE = False
except Exception:
    pytesseract = None
    TESSERACT_AVAILABLE = False

# EasyOCR fallback
try:
    import easyocr
    easy_reader = easyocr.Reader(['en'], gpu=False)
    EASYOCR_AVAILABLE = True
except Exception:
    easy_reader = None
    EASYOCR_AVAILABLE = False

st.set_page_config(page_title="Label Extractor Demo", layout="centered")
st.title("Product Label Extractor — Demo (Improved OCR + Fallback)")

col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload an image", type=['jpg','jpeg','png','bmp'])
with col2:
    sample_dir = st.text_input("Or enter folder with images (optional)", value="synth_output")
    images = []
    if os.path.isdir(sample_dir):
        images = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    selected = st.selectbox("Pick sample image (optional)", [""] + images)

use_bbox = st.checkbox("Use bbox CSV (crop to label) if available", value=True)
bbox_csv_path = st.text_input("Bbox CSV path (optional)", value="synth_labels_bboxes.csv")
use_easyocr = st.checkbox("Allow EasyOCR fallback (may be slower)", value=True)

# Reuse preprocessing from ocr_eval style
def preprocess_for_ocr(pil_img, enhance_contrast=True):
    arr = np.array(pil_img.convert('RGB'))
    h, w = arr.shape[:2]
    target_min = 600
    if min(h, w) < target_min:
        scale = target_min / min(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, blockSize=15, C=8)
    return Image.fromarray(th)

def run_tesseract_on_pil(pil_img, psm=6, oem=3):
    if not TESSERACT_AVAILABLE:
        return "", 0.0
    try:
        config = f'--oem {oem} --psm {psm}'
        data = pytesseract.image_to_data(pil_img, config=config, output_type=pytesseract.Output.DICT)
        texts = []
        confs = []
        for i, t in enumerate(data.get('text', [])):
            if t and t.strip():
                texts.append(t.strip())
                try:
                    confs.append(float(data['conf'][i]))
                except:
                    confs.append(-1.0)
        if not texts:
            return "", 0.0
        avg_conf = sum([c for c in confs if c >= 0]) / max(1, len([c for c in confs if c >= 0]))
        return "\n".join(texts), avg_conf
    except Exception:
        return "", 0.0

def run_easyocr_on_pil(pil_img):
    if not EASYOCR_AVAILABLE:
        return ""
    try:
        arr = np.array(pil_img.convert('RGB'))
        res = easy_reader.readtext(arr, detail=0)
        if not res:
            return ""
        return "\n".join(res)
    except Exception:
        return ""

# Normalize & parse (same heuristics as ocr_eval)
DATE_PATTERN = re.compile(
    r'(\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b|'            # dd/mm/yyyy or dd-mm-yyyy
    r'\b\d{1,2}[/\-\.]\d{2,4}\b|'                          # mm/yyyy or dd/yy
    r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[\s\.]*\d{2,4}\b)', re.I)
MRP_PATTERN = re.compile(r'([0-9]+(?:[.,][0-9]{1,2})?)')
BATCH_PATTERN = re.compile(r'\b([A-Za-z0-9\-\_/]{3,40})\b')

def normalize_ocr_text(raw):
    if not raw:
        return ""
    txt = raw
    txt = txt.replace('\uf0b7', ' ')
    txt = txt.replace('\u200b', '')
    txt = re.sub(r'[^\w\d\:\-\/\.\,₹]+', ' ', txt)
    def fix_rupee_in_line(line):
        low = line.lower()
        if 'mrp' in low or 'price' in low or 'rs' in low or 'inr' in low or '₹' in line:
            line = re.sub(r'(^|\s)[7]\s*(?=\d)', r' ₹', line)
            line = re.sub(r'(^|\s)[f]\s*(?=\d)', r' ₹', line, flags=re.I)
            line = re.sub(r'(^|\s)[r]\s*(?=\d)', r' ₹', line, flags=re.I)
            line = re.sub(r'\bmrp[\s\.\:]*7', 'MRP: ₹', line, flags=re.I)
        return line
    lines = [fix_rupee_in_line(l) for l in txt.splitlines()]
    txt = "\n".join(lines)
    txt = re.sub(r'\s+', ' ', txt).strip()
    txt = re.sub(r'(\b(MRP|Exp|Expiry|Batch|Lot|BRAND)\b)', r'\n\1', txt, flags=re.I)
    return txt.strip()

def simple_parse(ocr_text):
    if not ocr_text:
        return {'MRP': '', 'Expiry': '', 'Batch': ''}
    txt = normalize_ocr_text(ocr_text)
    lines = [l.strip() for l in re.split(r'[\n\r]+', txt) if l.strip()]
    if not lines:
        lines = [txt]
    mrp = ''
    expiry = ''
    batch = ''
    for line in lines:
        lower = line.lower()
        if 'mrp' in lower or 'price' in lower or '₹' in line or 'rs ' in lower or 'inr' in lower:
            cleaned = re.sub(r'(?i)(mrp|m\.?r\.?p|price|rs\.?|inr|rs:)', ' ', line)
            cleaned = cleaned.replace(',', '')
            m = MRP_PATTERN.search(cleaned)
            if m:
                mrp = m.group(1).replace(',', '.')
                continue
        if 'exp' in lower or 'expiry' in lower or 'best before' in lower or 'use by' in lower or 'mfg' in lower:
            d = DATE_PATTERN.search(line)
            if d:
                expiry = d.group(0)
                continue
            m = re.search(r'\b(0?[1-9]|1[0-2])[/\-\.]\d{4}\b', line)
            if m:
                expiry = m.group(0)
                continue
        if 'batch' in lower or 'lot' in lower or 'bn' in lower:
            parts = re.split(r'[:\-]\s*', line, maxsplit=1)
            candidate = parts[1].strip() if len(parts) > 1 and parts[1].strip() else line
            b_m = BATCH_PATTERN.search(candidate)
            if b_m:
                batch = b_m.group(1)
                continue
    combined = " ".join(lines)
    if not expiry:
        d = DATE_PATTERN.search(combined)
        if d:
            expiry = d.group(0)
    if not mrp:
        m = MRP_PATTERN.search(combined.replace(',', ''))
        if m:
            mrp = m.group(1).replace(',', '.')
    if not batch:
        tokens = re.findall(r'\b[A-Za-z0-9\-\_/]{3,40}\b', combined)
        for tok in reversed(tokens):
            if tok.lower() in ['mrp', 'exp', 'expiry', 'batch', 'lot']:
                continue
            if re.match(r'^\d{4}$', tok):
                continue
            if mrp and re.sub(r'\D','',tok) == re.sub(r'\D','',mrp):
                continue
            if DATE_PATTERN.search(tok):
                continue
            batch = tok
            break
    return {'MRP': mrp.strip(), 'Expiry': expiry.strip(), 'Batch': batch.strip()}

# --------------------------
# Streamlit UI logic
# --------------------------
st.markdown("---")

if uploaded or selected:
    try:
        if uploaded:
            image = Image.open(uploaded).convert('RGB')
            st.image(image, caption="Uploaded image", use_column_width=True)
            img_path = None
        else:
            img_path = os.path.join(sample_dir, selected)
            image = Image.open(img_path).convert('RGB')
            st.image(image, caption=f"Selected: {selected}", use_column_width=True)
    except Exception as e:
        st.error("Failed to open image: " + str(e))
        st.stop()

    # bbox map
    bbox_map = {}
    if use_bbox and os.path.exists(bbox_csv_path):
        try:
            with open(bbox_csv_path, newline='', encoding='utf-8') as bf:
                r = csv.DictReader(bf)
                for row in r:
                    bbox_map[row['image_name']] = (int(row['x1']),int(row['y1']),int(row['x2']),int(row['y2']))
        except Exception:
            bbox_map = {}

    crop_img = None
    if use_bbox and img_path:
        basename = os.path.basename(img_path)
        if basename in bbox_map:
            x1,y1,x2,y2 = bbox_map[basename]
            try:
                crop_img = image.crop((x1,y1,x2,y2))
                st.image(crop_img, caption="Cropped to bbox (from CSV)", use_column_width=True)
            except Exception:
                crop_img = None

    target_img = crop_img if crop_img is not None else image

    if st.button("Run OCR"):
        with st.spinner("Preprocessing and running OCR..."):
            prep = preprocess_for_ocr(target_img)
            st.image(prep, caption="Preprocessed image given to OCR", use_column_width=True)

            # Try Tesseract
            ttext, tconf = run_tesseract_on_pil(prep)
            final_text = ttext
            source = 'tesseract' if ttext else 'none'

            # Use EasyOCR if Tesseract missing or low-confidence or empty
            if (not ttext or len(ttext.strip()) < 6 or (tconf and tconf < 55)) and use_easyocr and EASYOCR_AVAILABLE:
                etext = run_easyocr_on_pil(prep)
                if etext and len(etext) >= len(ttext):
                    final_text = etext
                    source = 'easyocr'

            if not final_text:
                st.error("No text extracted (try disabling bbox, or try different image)")
            else:
                st.subheader("Raw OCR text (source: %s)" % source)
                st.text_area("OCR output", value=final_text, height=200)
                parsed = simple_parse(final_text)
                st.subheader("Parsed fields (best-effort)")
                st.json(parsed)
else:
    st.info("Upload an image or select one from the folder to begin.")