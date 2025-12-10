#!/usr/bin/env python3
"""
ocr_eval.py - Improved OCR evaluation using pytesseract + EasyOCR fallback.
- Better preprocessing (CLAHE + adaptive threshold + mild denoise)
- Use pytesseract.image_to_data to inspect confidences and fall back to EasyOCR when needed
- Improved parsing & post-processing for symbols like ₹ (avoid interpreting as '7')
"""

import os
import csv
import argparse
import re
from PIL import Image
import numpy as np
import cv2

# Tesseract path (uncomment / edit for Windows if needed)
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

# ---------------------------
# Preprocessing helper
# ---------------------------
def preprocess_for_ocr(pil_img, enhance_contrast=True):
    """
    Preprocess PIL image for OCR:
      - convert to RGB
      - resize if too small
      - CLAHE (contrast limited adaptive histogram equalization)
      - mild denoise (bilateral)
      - adaptive thresholding (keeps text edges)
    Returns a PIL image (grayscale or binary) ready for OCR.
    """
    img = pil_img.convert('RGB')
    arr = np.array(img)

    # Resize to reasonable size if small (keeps text readable)
    h, w = arr.shape[:2]
    target_min = 600
    scale = 1.0
    if min(h, w) < target_min:
        scale = target_min / min(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # CLAHE
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)

    # Mild denoise - bilateral preserves edges
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)

    # Adaptive threshold (better for varying illumination)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, blockSize=15, C=8)

    # Convert back to PIL
    return Image.fromarray(th)

# ---------------------------
# OCR helpers
# ---------------------------
def run_tesseract_on_pil(pil_img, lang='eng', psm=6, oem=3, min_confidence=50):
    """
    Run pytesseract on a PIL image.
    Uses image_to_data to compute average confidence. If average confidence is too low, returns empty string.
    Returns (text, avg_confidence)
    """
    if not TESSERACT_AVAILABLE:
        return "", 0.0

    try:
        config = f'--oem {oem} --psm {psm}'
        data = pytesseract.image_to_data(pil_img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
        # Concatenate text where conf > 0
        texts = []
        confs = []
        for i, txt in enumerate(data.get('text', [])):
            if txt and txt.strip():
                try:
                    c = float(data['conf'][i])
                except Exception:
                    c = -1.0
                # include everything but record confidence
                texts.append(txt.strip())
                confs.append(c)
        if not texts:
            return "", 0.0
        avg_conf = sum([c for c in confs if c >= 0]) / max(1, len([c for c in confs if c >= 0]))
        full_text = "\n".join(texts)
        # If average confidence below threshold, return empty to allow fallback
        if avg_conf < min_confidence:
            return full_text, avg_conf
        return full_text, avg_conf
    except Exception as e:
        return "", 0.0

def run_easyocr_on_pil(pil_img):
    """
    Run EasyOCR on PIL, return concatenated text lines (or empty string if not available).
    """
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

# ---------------------------
# Post-processing & parsing
# ---------------------------
DATE_PATTERN = re.compile(
    r'(\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b|'            # dd/mm/yyyy or dd-mm-yyyy
    r'\b\d{1,2}[/\-\.]\d{2,4}\b|'                          # mm/yyyy or dd/yy
    r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[\s\.]*\d{2,4}\b)', re.I)
MRP_PATTERN = re.compile(r'([0-9]+(?:[.,][0-9]{1,2})?)')
BATCH_PATTERN = re.compile(r'\b([A-Za-z0-9\-\_/]{3,40})\b')

def normalize_ocr_text(raw):
    """
    Clean common OCR noise:
      - replace multiple special chars
      - fix common mistakes where ₹ is read as 7 or as 'F' or '|'
      - normalize spaces
    """
    if not raw:
        return ""
    txt = raw

    # Replace weird unicode artifacts sometimes produced
    txt = txt.replace('\uf0b7', ' ')  # bullet-like
    txt = txt.replace('\u200b', '')   # zero-width space

    # Replace sequences of repeated non-alnum to single space except : / - . ,
    txt = re.sub(r'[^\w\d\:\-\/\.\,₹₹₹]+', ' ', txt)

    # Try to fix ₹ misreads in price contexts:
    # If a line contains 'mrp' or 'price' and there's a leading '7' directly before digits, swap to '₹'
    def fix_rupee_in_line(line):
        low = line.lower()
        if 'mrp' in low or 'price' in low or 'rs' in low or 'inr' in low:
            # replace common misreads: leading 7 or 'f' or 'r' that look like rupee sign
            line = re.sub(r'(^|\s)[7]\s*(?=\d)', r' ₹', line)
            line = re.sub(r'(^|\s)[f]\s*(?=\d)', r' ₹', line, flags=re.I)
            line = re.sub(r'(^|\s)[r]\s*(?=\d)', r' ₹', line, flags=re.I)
            # ensure 'mrp.' or 'mrp:' preserved
            line = re.sub(r'\bmrp[\s\.\:]*7', 'MRP: ₹', line, flags=re.I)
        return line

    lines = [fix_rupee_in_line(l) for l in txt.splitlines()]
    txt = "\n".join(lines)

    # Normalize multi-spaces
    txt = re.sub(r'\s+', ' ', txt).strip()
    # Put back some newlines for later line-based parsing
    txt = re.sub(r'(\b(MRP|Exp|Expiry|Batch|Lot|BRAND)\b)', r'\n\1', txt, flags=re.I)
    return txt.strip()

def extract_fields_from_text(ocr_text):
    """
    Extract mrp, expiry_date, batch_no from OCR text (best-effort)
    """
    if not ocr_text:
        return {'mrp': '', 'expiry_date': '', 'batch_no': ''}

    txt = normalize_ocr_text(ocr_text)

    # split into lines for heuristics
    lines = [l.strip() for l in re.split(r'[\n\r]+', txt) if l.strip()]
    if not lines:
        lines = [txt]

    mrp = ''
    expiry = ''
    batch = ''

    for line in lines:
        lower = line.lower()
        # MRP heuristics
        if 'mrp' in lower or 'price' in lower or '₹' in line or 'rs ' in lower or 'inr' in lower:
            cleaned = re.sub(r'(?i)(mrp|m\.?r\.?p|price|rs\.?|inr|rs:)', ' ', line)
            cleaned = cleaned.replace(',', '')
            m = MRP_PATTERN.search(cleaned)
            if m:
                mrp = m.group(1).replace(',', '.')
                continue

        # Expiry heuristics
        if 'exp' in lower or 'expiry' in lower or 'best before' in lower or 'use by' in lower or 'mfg' in lower:
            d = DATE_PATTERN.search(line)
            if d:
                expiry = d.group(0)
                continue
            m = re.search(r'\b(0?[1-9]|1[0-2])[/\-\.]\d{4}\b', line)
            if m:
                expiry = m.group(0)
                continue

        # Batch heuristics
        if 'batch' in lower or 'lot' in lower or 'bn' in lower:
            parts = re.split(r'[:\-]\s*', line, maxsplit=1)
            candidate = parts[1].strip() if len(parts) > 1 and parts[1].strip() else line
            b_m = BATCH_PATTERN.search(candidate)
            if b_m:
                batch = b_m.group(1)
                continue

    # fallback tries
    combined = " ".join(lines)
    if not expiry:
        d = DATE_PATTERN.search(combined)
        if d:
            expiry = d.group(0)

    if not mrp:
        m = MRP_PATTERN.search(combined.replace(',', ''))
        if m:
            mrp = m.group(1)

    if not batch:
        tokens = re.findall(r'\b[A-Za-z0-9\-\_/]{3,40}\b', combined)
        for tok in reversed(tokens):
            if tok.lower() in ['mrp', 'exp', 'expiry', 'batch', 'lot']:
                continue
            # ignore pure years
            if re.match(r'^\d{4}$', tok):
                continue
            if mrp and re.sub(r'\D','',tok) == re.sub(r'\D','',mrp):
                continue
            if DATE_PATTERN.search(tok):
                continue
            batch = tok
            break

    return {'mrp': (mrp or '').strip(), 'expiry_date': (expiry or '').strip(), 'batch_no': (batch or '').strip()}

# ---------------------------
# Main evaluation flow
# ---------------------------
def perform_ocr_with_fallback(pil_img, prefer_tesseract=True, min_confidence=55):
    """
    Try Tesseract first (if available). If it returns low confidence or empty, use EasyOCR fallback.
    Returns (ocr_text, source, confidence)
    """
    prep = preprocess_for_ocr(pil_img)
    # Try Tesseract
    if prefer_tesseract and TESSERACT_AVAILABLE:
        text, conf = run_tesseract_on_pil(prep, min_confidence=min_confidence)
        if text and conf >= min_confidence:
            return text, 'tesseract', conf
        # If Tesseract returned text but low confidence, keep it but try EasyOCR
        t_text = text
    else:
        t_text, conf = "", 0.0

    # EasyOCR fallback
    if EASYOCR_AVAILABLE:
        e_text = run_easyocr_on_pil(prep)
        if e_text and (not t_text or len(e_text) > len(t_text)):
            return e_text, 'easyocr', None
        # otherwise return tesseract output if present
        if t_text:
            return t_text, 'tesseract', conf

    # If nothing else, return whatever Tesseract produced
    return t_text or "", 'tesseract' if t_text else 'none', conf

def evaluate(csv_path, images_folder, bbox_csv=None, use_bbox=False, verbose=False, try_easyocr=True):
    # load bbox map if provided
    bbox_map = {}
    if bbox_csv and os.path.exists(bbox_csv):
        with open(bbox_csv, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                name = row['image_name']
                try:
                    bbox_map[name] = (int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2']))
                except:
                    continue

    total = 0
    exact_matches = {'mrp':0, 'expiry_date':0, 'batch_no':0}
    relaxed_matches = {'mrp':0, 'expiry_date':0, 'batch_no':0}
    results_rows = []

    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            img_name = row['image_name']
            img_path = os.path.join(images_folder, img_name)
            if not os.path.exists(img_path):
                if verbose:
                    print("Image not found:", img_path)
                continue

            bbox = bbox_map.get(img_name) if (use_bbox and bbox_map) else None
            pil = Image.open(img_path).convert('RGB')
            if bbox:
                try:
                    pil = pil.crop(bbox)
                except Exception:
                    pass

            # perform OCR with fallback
            ocr_text, source, confidence = perform_ocr_with_fallback(pil, prefer_tesseract=True, min_confidence=55)
            parsed = extract_fields_from_text(ocr_text)
            gt = {k: (row.get(k) or "").strip() for k in ['mrp','expiry_date','batch_no']}

            # normalize for comparison
            gt_t = {k: re.sub(r'[^0-9a-z/.\- ]+', '', gt[k].lower()) for k in gt}
            pred_t = {k: re.sub(r'[^0-9a-z/.\- ]+', '', (parsed[k] or "").lower()) for k in parsed}

            for k in gt.keys():
                if gt_t[k] and gt_t[k] == pred_t[k]:
                    exact_matches[k] += 1
                elif gt_t[k] and (gt_t[k] in pred_t[k] or pred_t[k] in gt_t[k] or re.sub(r'\D','',gt_t[k]) == re.sub(r'\D','',pred_t[k])):
                    relaxed_matches[k] += 1

            if verbose:
                print("Image:", img_name)
                print(" GT:", gt)
                print(" OCR_src:", source, "conf:", confidence)
                print(" OCR_text:", repr(ocr_text)[:250])
                print(" PARSED:", parsed)
                print("---")

            results_rows.append({
                'image': img_name,
                'gt_mrp': gt.get('mrp',''),
                'pred_mrp': parsed.get('mrp',''),
                'gt_expiry': gt.get('expiry_date',''),
                'pred_expiry': parsed.get('expiry_date',''),
                'gt_batch': gt.get('batch_no',''),
                'pred_batch': parsed.get('batch_no',''),
                'ocr_source': source,
                'raw_ocr': ocr_text.replace('\n',' | ')
            })

    out_csv = os.path.splitext(csv_path)[0] + '_ocr_results.csv'
    try:
        with open(out_csv, 'w', newline='', encoding='utf-8') as outf:
            fieldnames = ['image','gt_mrp','pred_mrp','gt_expiry','pred_expiry','gt_batch','pred_batch','ocr_source','raw_ocr']
            w = csv.DictWriter(outf, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(results_rows)
        print("Detailed OCR results saved to:", out_csv)
    except Exception as e:
        print("Failed to save results CSV:", e)

    print("Total evaluated:", total)
    for k in ['mrp','expiry_date','batch_no']:
        print(f"{k.upper()} - Exact: {exact_matches[k]}/{total}  Relaxed: {relaxed_matches[k]}/{total}")

# ---------------------------
# CLI
# ---------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Evaluate OCR on synthetic dataset (improved)')
    ap.add_argument('--csv', required=True, help='Path to synth_labels.csv')
    ap.add_argument('--images', required=True, help='Folder with synthetic images (synth_output)')
    ap.add_argument('--bboxes', default=None, help='Optional bbox CSV produced by generator')
    ap.add_argument('--use_bbox', action='store_true', help='Use bbox cropping before OCR')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--no_easyocr', action='store_true', help='Disable EasyOCR fallback')
    args = ap.parse_args()

    # honor easyocr flag
    if args.no_easyocr:
        EASYOCR_AVAILABLE = False

    evaluate(args.csv, args.images, bbox_csv=args.bboxes, use_bbox=args.use_bbox, verbose=args.verbose, try_easyocr=(not args.no_easyocr))