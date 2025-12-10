#!/usr/bin/env python3
"""
minor2.py - Upgraded scraper + product-aware synthetic generator (reads product_config.json)
Includes Smart Query Mode and optional image filtering (--filter) to discard cartoons/ads/logos.

Usage examples:
  python minor2.py scrape --product milk --num 40 --out scraped_images --filter
  python minor2.py scrape --query "bread packet packaging" --num 20 --out scraped_images --filter
  python minor2.py generate --input_dir scraped_images --out_dir synth_milk --per 4 --product milk --csv synth_milk_labels.csv --bboxes
  python minor2.py all --product bread --num 20 --per 3 --filter
"""

import os
import sys
import json
import time
import random
import argparse
import traceback
import re
from io import BytesIO
from datetime import datetime, timedelta
from urllib.parse import quote_plus, urljoin
from math import ceil

# Imaging
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
import numpy as np
import cv2  # requires opencv-python

# Networking / scraping
import requests

# BeautifulSoup import with friendly fallback message
try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None
    print("Warning: BeautifulSoup not installed. Install with `pip install beautifulsoup4` to enable scraping.")

# ----------------------------
# Product config (defaults included)
# ----------------------------
DEFAULT_PRODUCT_CONFIG = {
    "default": {
        "mrp_range": [10, 1000],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "months",
        "expiry_range": [1, 12],
        "expiry_formats": ["%d/%m/%Y", "%m/%Y", "%b %Y", "%Y-%m-%d"],
        "batch_prefix": "B",
        "extra_fields": ["brand"],
        "brands": ["Acme"]
    },
    "bread": {
        "mrp_range": [20, 60],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "days",
        "expiry_range": [3, 7],
        "expiry_formats": ["%d/%m/%Y", "%d-%m-%Y"],
        "batch_prefix": "B",
        "extra_fields": ["brand", "weight"],
        "brands": ["FarmFresh", "BakeHouse", "DailyBread"]
    },
    "milk": {
        "mrp_range": [25, 80],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "days",
        "expiry_range": [2, 7],
        "expiry_formats": ["%d/%m/%Y", "%m/%Y"],
        "batch_prefix": "LOT-",
        "extra_fields": ["brand", "fat_percent", "volume_ml"],
        "brands": ["DailyDairy", "FreshMilkCo", "PureFarm"]
    },
    "biscuit": {
        "mrp_range": [5, 50],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "months",
        "expiry_range": [3, 12],
        "expiry_formats": ["%m/%Y", "%b %Y"],
        "batch_prefix": "BATCH-",
        "extra_fields": ["brand", "net_weight", "flavour"],
        "brands": ["CrispBite", "SweetCrunch", "SnackTime"]
    },
    "snacks": {
        "mrp_range": [10, 150],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "months",
        "expiry_range": [3, 12],
        "expiry_formats": ["%m/%Y", "%b %Y"],
        "batch_prefix": "CHP-",
        "extra_fields": ["brand", "net_weight", "flavour"],
        "brands": ["Crunchy", "SaltNSpice", "Chipster"]
    },
    "juice": {
        "mrp_range": [30, 150],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "months",
        "expiry_range": [6, 18],
        "expiry_formats": ["%m/%Y", "%b %Y"],
        "batch_prefix": "J-",
        "extra_fields": ["brand", "volume_ml", "flavour"],
        "brands": ["JuiceLand", "FruitSplash", "Vitaboost"]
    },
    "yogurt": {
        "mrp_range": [15, 80],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "days",
        "expiry_range": [7, 30],
        "expiry_formats": ["%d/%m/%Y", "%m/%Y"],
        "batch_prefix": "YG-",
        "extra_fields": ["brand", "fat_percent", "volume_ml"],
        "brands": ["Yumi", "FreshCup", "DahiDelight"]
    },
    "chocolate": {
        "mrp_range": [10, 200],
        "mrp_endings": [".00", ".50", ".99", ""],
        "expiry_type": "months",
        "expiry_range": [6, 36],
        "expiry_formats": ["%m/%Y", "%b %Y", "%Y-%m-%d"],
        "batch_prefix": "CHOC-",
        "extra_fields": ["brand", "net_weight", "cocoa_percent", "flavour"],
        "brands": ["ChocoDelight", "CocoaLand", "SweetTooth"]
    }
}

PRODUCT_CONFIG_PATH = "product_config.json"

def load_product_config(path=PRODUCT_CONFIG_PATH):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            # Merge defaults for missing fields
            for k, v in DEFAULT_PRODUCT_CONFIG.items():
                if k not in cfg:
                    cfg[k] = v
                else:
                    for kk, vv in v.items():
                        if kk not in cfg[k]:
                            cfg[k][kk] = vv
            return cfg
        except Exception as e:
            print("Warning: failed to load product_config.json - using internal defaults.", e)
            return DEFAULT_PRODUCT_CONFIG
    else:
        return DEFAULT_PRODUCT_CONFIG

PRODUCT_CONFIG = load_product_config()

# ----------------------------
# Smart query mapping for product scraping
# ----------------------------
PRODUCT_QUERIES = {
    "bread": [
        "bread packet packaging front view photo",
        "bread loaf wrapper front side close-up",
        "sliced bread pack shot front"
    ],

    "milk": [
        "milk packet packaging front view (pouch)",
        "Amul Taaza milk packet front photo",
        "Nandini milk pouch front side packaging",
        "milk tetra pack front face product photo"
    ],

    "biscuit": [
        "Oreo biscuit packet front packaging photo",
        "Parle G biscuit wrapper front view image",
        "Marie Gold biscuit pack shot front",
    ],

    "snacks": [
        "Lays chips packet front packaging close-up",
        "potato chips packet front view photo",
        "snack chips pack shot front side",
        "Kurkure packet front packaging"
    ],

    "juice": [
        "fruit juice tetra pack front packaging photo",
        "juice carton front view pack shot",
        "Real juice packaging front side"
    ],

    "yogurt": [
        "curd packet pouch front packaging photo",
        "yogurt cup packaging front view product",
        "dahi pouch front pack shot"
    ],

    "chocolate": [
        "Cadbury chocolate wrapper front packaging",
        "Dairy Milk chocolate bar packet front photo",
        "chocolate bar wrapper front view pack shot",
        "Snickers chocolate bar packaging front"
    ]
}

# ----------------------------
# Helpers for product-based generation (unchanged)
# ----------------------------
def gen_mrp_for(product_type):
    p = PRODUCT_CONFIG.get(product_type, PRODUCT_CONFIG.get('default'))
    low, high = p.get('mrp_range', [10, 1000])
    endings = p.get('mrp_endings', [".00", ".50", ".99", ""])
    base_val = random.uniform(low, high)
    end = random.choice(endings)
    if end == "":
        if random.random() < 0.6:
            return f"{int(base_val)}"
        else:
            return f"{base_val:.2f}"
    else:
        return f"{int(base_val)}{end}"

def gen_expiry_for(product_type):
    p = PRODUCT_CONFIG.get(product_type, PRODUCT_CONFIG.get('default'))
    now = datetime.now()
    etype = p.get('expiry_type', 'months')
    rng = p.get('expiry_range', [1, 12])
    if etype == 'days':
        delta = random.randint(rng[0], rng[1])
        exp = now + timedelta(days=delta)
    elif etype == 'months':
        months = random.randint(rng[0], rng[1])
        exp = now + timedelta(days=30 * months)
    elif etype == 'years':
        years = random.randint(rng[0], rng[1])
        exp = now + timedelta(days=365 * years)
    else:
        exp = now + timedelta(days=30)
    fmts = p.get('expiry_formats', ["%d/%m/%Y", "%m/%Y", "%b %Y", "%Y-%m-%d"])
    fmt = random.choice(fmts)
    return exp.strftime(fmt)

def gen_batch_for(product_type):
    p = PRODUCT_CONFIG.get(product_type, PRODUCT_CONFIG.get('default'))
    prefix = p.get('batch_prefix', 'B')
    if prefix.upper().startswith("LOT"):
        return f"{prefix}{random.randint(1000,999999)}"
    if prefix.isalpha():
        return f"{prefix}{random.randint(10000,999999)}"
    return f"{prefix}{random.randint(1000,999999)}"

def gen_extra_fields_for(product_type):
    p = PRODUCT_CONFIG.get(product_type, PRODUCT_CONFIG.get('default'))
    extra = {}
    fields = p.get('extra_fields', [])
    brands = p.get('brands', [])
    for f in fields:
        fn = f.lower()
        if fn == 'brand':
            extra['brand'] = random.choice(brands) if brands else "BrandX"
        elif fn in ('weight', 'net_weight'):
            extra[f] = f"{random.choice([200,250,300,400,500])}g"
        elif fn in ('volume_ml', 'volume'):
            extra[f] = f"{random.choice([200,250,300,500,1000])}ml"
        elif fn == 'fat_percent':
            extra[f] = random.choice(["1%","2%","3.5%"])
        elif fn == 'flavour':
            extra[f] = random.choice(["Chocolate","Vanilla","Masala","Plain"])
        else:
            extra[f] = ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=6))
    return extra

# ----------------------------
# Utility functions
# ----------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def sanitize_filename(s: str):
    s = re.sub(r'[\\/*?:"<>|]', "", s)
    s = re.sub(r'\s+', '_', s.strip())
    return s[:200]

# ----------------------------
# Filter heuristic: is_photograph()
# ----------------------------
def is_photograph(pil_img, verbose=False):
    """
    Return True if the PIL image looks like a photograph (not cartoon/logo/illustration).
    Heuristics:
      - Edge/textures: variance of Laplacian and Canny edge density
      - Entropy of color histogram
      - Colorfulness metric
      - Saturation ratio
      - Unique color ratio
    Tune thresholds if needed.
    """
    try:
        img = pil_img.convert('RGB')
        arr = np.array(img)
        h, w = arr.shape[:2]
        pixels = h * w

        # Resize for speed
        small = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

        # 1) Laplacian variance (focus / texture)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        var_lap = float(lap.var())

        # 2) Edge density using Canny
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(edges.sum()) / (255.0 * edges.size)  # between 0 and 1

        # 3) Entropy of grayscale histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / (hist.sum() + 1e-9)
        entropy = -np.sum([p * np.log2(p) for p in hist_norm if p > 0])

        # 4) Colorfulness metric (Hasler & Suesstrunk)
        (r, g, b) = cv2.split(small.astype("float"))
        rg = np.abs(r - g)
        yb = np.abs(0.5 * (r + g) - b)
        std_rg = np.std(rg)
        std_yb = np.std(yb)
        mean_rg = np.mean(rg)
        mean_yb = np.mean(yb)
        colorfulness = np.sqrt(std_rg**2 + std_yb**2) + 0.3 * np.sqrt(mean_rg**2 + mean_yb**2)

        # 5) Saturation ratio (HSV)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1] / 255.0
        sat_ratio = float((sat > 0.35).sum()) / sat.size

        # 6) Unique color ratio (quantize colors)
        # Convert small image to 8-bit tuples and count unique colors
        flattened = small.reshape(-1, 3)
        # quantize to 8 levels each channel to detect large flat areas quickly
        q = (flattened // 32).astype(np.uint8)
        uniq = np.unique(q, axis=0).shape[0]
        uniq_ratio = uniq / float(q.shape[0])

        if verbose:
            print(f"[filter] var_lap={var_lap:.2f}, edge_density={edge_density:.4f}, entropy={entropy:.2f}, colorfulness={colorfulness:.2f}, sat_ratio={sat_ratio:.2f}, uniq_ratio={uniq_ratio:.4f}")

        # Debug line: detailed metrics (easier tuning)
        if verbose:
            print(f"[filter-debug] var_lap={var_lap:.2f}, edge_density={edge_density:.6f}, entropy={entropy:.3f}, colorfulness={colorfulness:.2f}, sat_ratio={sat_ratio:.3f}, uniq_ratio={uniq_ratio:.6f}")

        # Heuristic thresholds (tuned for packaging photos)
        # photos usually: var_lap > 15, edge_density > 0.0015, entropy > 4.5, colorfulness > 10, uniq_ratio > 0.005
        checks = 0
        passed = 0

        if var_lap > 12.0:
            passed += 1
        checks += 1

        if edge_density > 0.001:
            passed += 1
        checks += 1

        if entropy > 4.0:
            passed += 1
        checks += 1

        if colorfulness > 6.0:
            passed += 1
        checks += 1

        if sat_ratio > 0.04:
            passed += 1
        checks += 1

        if uniq_ratio > 0.002:
            passed += 1
        checks += 1

        # decide: require >=4 of 6 heuristics to pass
        return passed >= 4

    except Exception as e:
        if verbose:
            print("Filter error:", e)
        return True  # fallback: keep image if filter fails

# ----------------------------
# Simple Bing Image Scraper (best-effort)
# ----------------------------
class BingImageScraper:
    def __init__(self, session=None, user_agent=None):
        self.session = session or requests.Session()
        ua = user_agent or 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
        self.session.headers.update({'User-Agent': ua, 'Accept-Language': 'en-US,en;q=0.5'})

    def _search_url(self, query):
        q = quote_plus(query)
        return f"https://www.bing.com/images/search?q={q}&qft=+filterui:imagesize-large&form=IRFLTR"

    def scrape(self, query, out_folder='scraped_images', num_images=30, delay=1.0, filter_photos=False, verbose=False):
        out_folder = ensure_dir(out_folder)
        if BeautifulSoup is None:
            print("BeautifulSoup (bs4) not installed. Install with `pip install beautifulsoup4` to enable scraping.")
            return 0
        url = self._search_url(query)
        if verbose:
            print(f"Searching Bing for: {query}")
        try:
            r = self.session.get(url, timeout=15)
            r.raise_for_status()
            html = r.text
        except Exception as e:
            print("Failed to fetch Bing search page:", e)
            return 0

        soup = BeautifulSoup(html, 'html.parser')
        containers = soup.find_all('a', {'class': 'iusc'}) or soup.find_all('img', class_='mimg')
        if verbose:
            print("Found", len(containers), "candidates (page-level).")
        downloaded = 0
        seen = set()

        for c in containers:
            if downloaded >= num_images:
                break
            try:
                img_url = None
                if c.name == 'a':
                    m = c.get('m')
                    if m:
                        murl = re.search(r'"murl":"([^"]+)"', m)
                        if murl:
                            img_url = murl.group(1)
                    if not img_url:
                        img = c.find('img')
                        if img:
                            img_url = img.get('src') or img.get('data-src')
                else:
                    img_url = c.get('src') or c.get('data-src')
                if not img_url:
                    continue
                if img_url.startswith('//'):
                    img_url = 'https:' + img_url
                if not img_url.startswith('http'):
                    img_url = urljoin('https://www.bing.com', img_url)
                if img_url in seen:
                    continue
                seen.add(img_url)
                if any(k in img_url.lower() for k in ['thumb', 'thumbnail', '150x150', '200x200', 'small', 'icon']):
                    continue

                resp = self.session.get(img_url, timeout=15)
                resp.raise_for_status()
                content = resp.content

                # try to open
                try:
                    im = Image.open(BytesIO(content)).convert('RGB')
                except Exception:
                    continue

                w, h = im.size
                if w < 200 or h < 200:
                    if verbose:
                        print("Skipping small image:", img_url, "size:", w, h)
                    continue

                # FILTER check: if filter_photos True, skip non-photograph images
                if filter_photos:
                    ok = is_photograph(im, verbose=verbose)
                    if not ok:
                        if verbose:
                            print("Filtered (non-photo) :", img_url)
                        continue

                ext = 'jpg'
                fname = sanitize_filename(query) + f"_{downloaded+1}.{ext}"
                path = os.path.join(out_folder, fname)
                with open(path, 'wb') as f:
                    f.write(content)
                if verbose:
                    print("Saved:", path)
                downloaded += 1
                time.sleep(delay)
            except Exception as e:
                if verbose:
                    print("skip:", str(e)[:120])
                continue

        if verbose:
            print("Downloaded:", downloaded)
        return downloaded

# ----------------------------
# Synthetic generator (unchanged from prior version)
# ----------------------------
class SyntheticProductLabelGenerator:
    def __init__(self, input_folder, output_folder, csv_path='synth_labels.csv', product_type='bread'):
        self.input_folder = input_folder
        self.output_folder = ensure_dir(output_folder)
        self.csv_path = csv_path
        self.product_type = product_type if product_type in PRODUCT_CONFIG else 'default'
        self.font_candidates = [
            "arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
        ]
        self.font_cache = {}

    def _load_font(self, size):
        if size in self.font_cache:
            return self.font_cache[size]
        for p in self.font_candidates:
            try:
                f = ImageFont.truetype(p, size=size)
                self.font_cache[size] = f
                return f
            except Exception:
                continue
        f = ImageFont.load_default()
        self.font_cache[size] = f
        return f

    def _draw_text_block(self, base_img, lines):
        image = base_img.convert('RGBA')
        w, h = image.size
        draw = ImageDraw.Draw(image)
        base_font = max(14, int(h * 0.032))
        large_font = max(base_font + 2, int(h * 0.038))
        fonts = []
        for ln in lines:
            if ln.get('field') == 'mrp' or ln.get('field') == 'batch':
                fonts.append(self._load_font(large_font))
            else:
                fonts.append(self._load_font(base_font))
        max_w = 0
        heights = []
        for i, ln in enumerate(lines):
            f = fonts[i]
            bbox = draw.textbbox((0, 0), ln['text'], font=f)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            max_w = max(max_w, tw)
            heights.append(th)
        pad_x = max(8, int(w * 0.02))
        pad_y = max(6, int(h * 0.015))
        spacing = int(sum(heights) * 0.16) or 6
        block_w = max_w + pad_x * 2
        block_h = sum(heights) + pad_y * 2 + spacing * (len(lines) - 1)
        margin = max(8, int(min(w,h) * 0.03))
        base_x = random.randint(margin, max(margin, w - block_w - margin))
        base_y = random.randint(margin, max(margin, h - block_h - margin))
        overlay = Image.new('RGBA', image.size, (255,255,255,0))
        od = ImageDraw.Draw(overlay)
        rect = (base_x - 6, base_y - 6, base_x + block_w + 6, base_y + block_h + 6)
        od.rectangle(rect, fill=(255,255,255,230), outline=(210,210,210,220))
        image = Image.alpha_composite(image, overlay)
        draw = ImageDraw.Draw(image)
        y = base_y + pad_y
        line_bboxes = []
        for i, ln in enumerate(lines):
            f = fonts[i]
            x = base_x + pad_x
            draw.text((x, y), ln['text'], font=f, fill=(10,10,10))
            tb = draw.textbbox((x,y), ln['text'], font=f)
            x1, y1, x2, y2 = tb
            line_bboxes.append({'field': ln.get('field','line'), 'text': ln['text'], 'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2)})
            y += heights[i] + spacing
        whole_bbox = (int(base_x), int(base_y), int(base_x + block_w), int(base_y + block_h))
        result = image.convert('RGB')
        return result, whole_bbox, line_bboxes

    def _augment_image(self, img):
        arr = np.array(img).astype(np.int16)
        if random.random() > 0.5:
            b = random.randint(-15, 15)
            arr = np.clip(arr + b, 0, 255)
        if random.random() > 0.7:
            noise = np.random.randint(-8, 8, arr.shape, dtype=np.int16)
            arr = np.clip(arr + noise, 0, 255)
        return Image.fromarray(arr.astype('uint8'))

    def generate(self, images_per_input=5, allowed_exts=('.jpg','.jpeg','.png','.bmp'), write_bbox_csv=True):
        files = [f for f in os.listdir(self.input_folder) if f.lower().endswith(allowed_exts)]
        print("Found", len(files), "input images in", self.input_folder)
        csv_rows = []
        bbox_rows = []
        total = 0
        for f in files:
            src = os.path.join(self.input_folder, f)
            try:
                with Image.open(src) as im:
                    im = im.convert('RGB')
                    base_name = os.path.splitext(f)[0]
                    safe = sanitize_filename(base_name)
                    for i in range(images_per_input):
                        mrp = gen_mrp_for(self.product_type)
                        exp = gen_expiry_for(self.product_type)
                        batch = gen_batch_for(self.product_type)
                        extra = gen_extra_fields_for(self.product_type)
                        lines = [
                            {'field': 'mrp', 'text': f"MRP: ₹{mrp}"},
                            {'field': 'expiry', 'text': f"Exp: {exp}"},
                            {'field': 'batch', 'text': f"Batch: {batch}"}
                        ]
                        for k, v in extra.items():
                            lines.append({'field': k, 'text': f"{k.upper()}: {v}"})
                        img_with_text, whole_bbox, line_bboxes = self._draw_text_block(im, lines)
                        img_aug = self._augment_image(img_with_text)
                        out_name = f"{safe}_aug{i+1}.jpg"
                        out_path = os.path.join(self.output_folder, out_name)
                        img_aug.save(out_path, format='JPEG', quality=90)
                        csv_rows.append({
                            'image_name': out_name,
                            'mrp': mrp,
                            'expiry_date': exp,
                            'batch_no': batch,
                            'extra_fields': json.dumps(extra, ensure_ascii=False)
                        })
                        if write_bbox_csv:
                            bbox_rows.append({
                                'image_name': out_name,
                                'x1': whole_bbox[0],
                                'y1': whole_bbox[1],
                                'x2': whole_bbox[2],
                                'y2': whole_bbox[3],
                                'line_bboxes': json.dumps(line_bboxes, ensure_ascii=False)
                            })
                        total += 1
                        print("Generated:", out_name)
            except UnidentifiedImageError:
                print("Skipping (unrecognized):", f)
            except Exception as e:
                print("Error processing", f, ":", e)
                traceback.print_exc()
        try:
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as cf:
                fieldnames = ['image_name', 'mrp', 'expiry_date', 'batch_no', 'extra_fields']
                import csv as _csv
                w = _csv.DictWriter(cf, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(csv_rows)
            print("Saved labels CSV:", os.path.abspath(self.csv_path))
        except Exception as e:
            print("Failed to save labels CSV:", e)
        if write_bbox_csv:
            bbox_path = os.path.splitext(self.csv_path)[0] + '_bboxes.csv'
            try:
                with open(bbox_path, 'w', newline='', encoding='utf-8') as bf:
                    fieldnames = ['image_name', 'x1', 'y1', 'x2', 'y2', 'line_bboxes']
                    import csv as _csv
                    w = _csv.DictWriter(bf, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(bbox_rows)
                print("Saved bbox CSV (with per-line boxes):", os.path.abspath(bbox_path))
            except Exception as e:
                print("Failed to save bbox CSV:", e)
        print("Total synthetic images generated:", total)
        return total

# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Scrape images and generate product-aware synthetic images (minor2)")
    sub = parser.add_subparsers(dest='action', required=True)
    ps = sub.add_parser('scrape', help='Scrape images from Bing')
    ps.add_argument('--query', '-q', required=False, help='Search query (e.g., "bread packet packaging")')
    ps.add_argument('--product', '-P', required=False, help='Use smart product queries (e.g., milk, bread, biscuit, chips, chocolate)')
    ps.add_argument('--out', '-o', default='scraped_images', help='Output folder for scraped images')
    ps.add_argument('--num', '-n', type=int, default=30, help='Number of images to download in total (distributed across queries if --product used)')
    ps.add_argument('--filter', action='store_true', help='Filter out non-photographic (cartoon/logo/ads) images')
    ps.add_argument('--verbose', action='store_true', help='Verbose logging for scraping/filtering')
    pg = sub.add_parser('generate', help='Generate synthetic dataset from local images')
    pg.add_argument('--input_dir', '-i', required=True, help='Folder with input images')
    pg.add_argument('--out_dir', '-o', default='synth_output', help='Folder to save synthetic images')
    pg.add_argument('--per', '-p', type=int, default=5, help='Variations per input image')
    pg.add_argument('--csv', default='synth_labels.csv', help='CSV path to write labels')
    pg.add_argument('--product', default='bread', help='Product type (bread,milk,biscuit,snacks,juice,yogurt,chocolate)')
    pg.add_argument('--bboxes', action='store_true', help='Write bbox CSV with per-line boxes')
    pa = sub.add_parser('all', help='Scrape then generate')
    pa.add_argument('--product', default='bread')
    pa.add_argument('--scrape_out', default='scraped_images')
    pa.add_argument('--num', '-n', type=int, default=40)
    pa.add_argument('--per', '-p', type=int, default=4)
    pa.add_argument('--synth_out', default='synth_output')
    pa.add_argument('--synth_csv', default='synth_labels.csv')
    pa.add_argument('--filter', action='store_true', help='Apply filter during scraping (non-photo removal)')
    args = parser.parse_args()

    if args.action == 'scrape':
        s = BingImageScraper()
        # If product provided, use smart queries
        if args.product:
            product = args.product.lower()
            # product alias map
            PRODUCT_ALIASES = {'chips': 'snacks', 'chip': 'snacks', 'snack': 'snacks'}
            product = PRODUCT_ALIASES.get(product, product)

            if product not in PRODUCT_QUERIES:
                print(f"Product '{product}' not supported for smart scraping. Supported:", list(PRODUCT_QUERIES.keys()))
                return
            queries = PRODUCT_QUERIES[product]
            out_root = ensure_dir(args.out)
            product_folder = os.path.join(out_root, product)
            ensure_dir(product_folder)
            # distribute num across queries
            total_needed = args.num
            per_query = max(1, ceil(total_needed / len(queries)))
            downloaded_total = 0
            for q in queries:
                remaining = total_needed - downloaded_total
                if remaining <= 0:
                    break
                to_fetch = min(per_query, remaining)
                print(f"\n--- Smart-scrape: '{product}' query -> {q} (target {to_fetch})")
                got = s.scrape(q, out_folder=product_folder, num_images=to_fetch, delay=1.0, filter_photos=args.filter, verbose=args.verbose)
                downloaded_total += got
                time.sleep(1.0)
            print(f"\nSmart scrape complete. Saved ~{downloaded_total} images to: {os.path.abspath(product_folder)}")
        else:
            # classic single query mode
            if not args.query:
                print("Error: Provide --query or --product for scraping.")
                return
            s.scrape(args.query, out_folder=args.out, num_images=args.num, delay=1.0, filter_photos=args.filter, verbose=args.verbose)

    elif args.action == 'generate':
        gen = SyntheticProductLabelGenerator(args.input_dir, args.out_dir, csv_path=args.csv, product_type=args.product)
        gen.generate(images_per_input=args.per, write_bbox_csv=args.bboxes)

    elif args.action == 'all':
        product = args.product.lower()
        # product alias map
        PRODUCT_ALIASES = {'chips': 'snacks', 'chip': 'snacks', 'snack': 'snacks'}
        product = PRODUCT_ALIASES.get(product, product)

        s = BingImageScraper()
        if product in PRODUCT_QUERIES:
            queries = PRODUCT_QUERIES[product]
            out_root = ensure_dir(args.scrape_out)
            product_folder = os.path.join(out_root, product)
            ensure_dir(product_folder)
            per_query = max(1, ceil(args.num / len(queries)))
            downloaded_total = 0
            for q in queries:
                remaining = args.num - downloaded_total
                if remaining <= 0:
                    break
                to_fetch = min(per_query, remaining)
                print(f"\n--- Smart-scrape (all): '{product}' query -> {q} (target {to_fetch})")
                got = s.scrape(q, out_folder=product_folder, num_images=to_fetch, delay=1.0, filter_photos=args.filter, verbose=args.filter)
                downloaded_total += got
                time.sleep(1.0)
            if downloaded_total <= 0:
                print("No images scraped; aborting generation.")
                return
            gen = SyntheticProductLabelGenerator(product_folder, args.synth_out, csv_path=args.synth_csv, product_type=product)
            gen.generate(images_per_input=args.per, write_bbox_csv=True)
        else:
            print("Product not supported for 'all' smart mode. Use --query instead or pick supported product.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
