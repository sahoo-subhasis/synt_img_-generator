📘 README — Product Label Extraction System (Scraping + Synthetic Dataset + OCR + Streamlit App)
📌 Project Overview

This project is an end-to-end pipeline that:

Scrapes product images (bread/milk packets etc.) from the internet

Generates synthetic labelled images by adding MRP, Expiry Date, and Batch Number

Stores metadata (MRP, Expiry, Batch) in a CSV

Runs OCR (Tesseract) to read labels from images

Evaluates OCR accuracy

Provides a Streamlit Web App for live demo

This is a complete minor-project ready system with data collection, data generation, AI/OCR processing, evaluation, and UI.

🏗️ Project Structure
your_project/
│── minor.py                     # Main CLI tool (scrape + generate)
│── ocr_eval.py                  # OCR accuracy evaluation
│── streamlit_app.py             # Web UI for OCR demo
│── requirements.txt             # Python dependencies
│── README.md                    # Project documentation
│
│── scraped_images/              # Auto-created (downloaded images)
│── synth_output/                # Auto-created (synthetic images)
│── synth_labels.csv             # Generated labels
│── synth_labels_bboxes.csv      # Generated bounding boxes
│
└── fonts/                       # Optional dotted fonts


🔧 Installation
1. Install Python Dependencies

Run:
pip install -r requirements.txt

2. Install Tesseract OCR (Required)
Windows (Recommended Build)

Download from:
🔗 https://github.com/UB-Mannheim/tesseract/wiki

Install it.

Default path:

C:\Program Files\Tesseract-OCR\tesseract.exe

Add this line in both ocr_eval.py and streamlit_app.py:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

🚀 How to Use the Project
1. Scrape Images

Run:

python minor.py scrape --query "bread packet packaging" --num 30


This downloads images into:

scraped_images/

2. Generate Synthetic Dataset

Run:

python minor.py generate --input_dir scraped_images --out_dir synth_output --per 5


This creates:

Synthetic images

synth_labels.csv

synth_labels_bboxes.csv

3. Full Pipeline (Scrape + Generate)
python minor.py all --query "bread packet packaging" --num 30 --per 4

4. Run OCR Evaluation

To compare OCR output with ground truth CSV:

python ocr_eval.py --csv synth_labels.csv --images synth_output --bboxes synth_labels_bboxes.csv --use_bbox --verbose


This prints accuracy for:

MRP

Expiry date

Batch number

5. Run the Web App (Streamlit)
streamlit run streamlit_app.py


Features:

Upload any packet image

OR choose from synthetic dataset

Run OCR using Tesseract

View extracted MRP, Expiry Date, Batch Number

Optional cropping using bounding box CSV

Clean and interactive demo

Perfect for viva presentation!

📊 Result Example (OCR Evaluation)

Sample metrics from synthetic dataset:

Total evaluated: 84
MRP - Relaxed accuracy: ~70%
Expiry Date - Relaxed accuracy: ~73%
Batch Number - Very low (expected due to random alphanumeric text)


Insight:

OCR works well for numbers and dates

Struggles on short/random batch numbers

Can be improved using YOLO or larger font size

🧠 Key Technologies Used
Python Libraries

requests

BeautifulSoup

Pillow

numpy

pytesseract

streamlit

lxml

Concepts Used

Web Scraping

Synthetic Data Generation

OCR Text Extraction

Data Annotation

Bounding Box generation

Image Augmentation

Accuracy Evaluation

Frontend UI (Streamlit)

📈 Future Improvements

Train a YOLO model for text detection

Use EasyOCR / PaddleOCR for higher accuracy

Deploy the model on cloud (Streamlit Cloud / Heroku)

Add barcode & QR detection

Improve synthetic font clarity for batch numbers