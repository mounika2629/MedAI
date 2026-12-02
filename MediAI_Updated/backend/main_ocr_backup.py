from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware

import pytesseract
import cv2
import numpy as np

from PIL import Image, ImageOps
import io
import re

# 1. CREATE FASTAPI APPLICATION

app = FastAPI(
    title="Smart Health Monitoring API",
    description="Health Report and Prescription OCR Backend",
    version="2.0"
)

# 2. ENABLE CORS

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. TESSERACT CONFIGURATION

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# 4. FILE SIZE LIMIT

MAX_FILE_SIZE = 5 * 1024 * 1024

# 5. HEALTH PARAMETERS

HEALTH_PARAMETERS = {
    "glucose": ["glucose", "blood sugar"],
    "hemoglobin": ["hemoglobin", "haemoglobin", "hb"],
    "cholesterol": ["cholesterol"],
    "hdl": ["hdl"],
    "ldl": ["ldl"],
    "triglycerides": ["triglycerides"],
    "creatinine": ["creatinine"],
    "urea": ["urea"],
    "platelets": ["platelets"],
    "wbc": ["wbc", "white blood cells"],
    "rbc": ["rbc", "red blood cells"],
    "vitamin_d": ["vitamin d"],
    "vitamin_b12": ["vitamin b12"],
    "tsh": ["tsh"],
    "hba1c": ["hba1c", "hb a1c"],
}

# 6. HOME API

@app.get("/")
async def home():
    return {
        "message": "Smart Health Monitoring API is running!"
    }

# 7. IMAGE PREPROCESSING

def preprocess_image(image_bytes):

    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")

    image_array = np.array(image)

    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    # Increase image size
    height, width = gray.shape

    gray = cv2.resize(
        gray,
        (width * 2, height * 2),
        interpolation=cv2.INTER_CUBIC
    )

    # Remove image noise
    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        10,
        7,
        21
    )

    # Improve contrast
    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(denoised)

    # Threshold image
    _, threshold = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return [
        Image.fromarray(enhanced),
        Image.fromarray(threshold)
    ]

# 8. OCR TEXT EXTRACTION

def extract_text(images):

    best_text = ""
    best_score = -1

    for image in images:

        for psm in [6, 11]:

            data = pytesseract.image_to_data(
                image,
                config=f"--oem 3 --psm {psm}",
                output_type=pytesseract.Output.DICT
            )

            confidences = [
                float(c)
                for c, word in zip(
                    data["conf"],
                    data["text"]
                )
                if word.strip() and float(c) >= 0
            ]

            average_confidence = (
                sum(confidences) / len(confidences)
                if confidences else 0
            )

            text = pytesseract.image_to_string(
                image,
                config=f"--oem 3 --psm {psm}"
            )

            score = average_confidence + len(text.strip()) * 0.01

            if text.strip() and score > best_score:
                best_score = score
                best_text = text

    return best_text

# 9. DETECT HEALTH PARAMETERS

def detect_parameters(text):

    detected = {}

    for parameter, aliases in HEALTH_PARAMETERS.items():

        for alias in aliases:

            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"

            if re.search(pattern, text, re.IGNORECASE):

                detected[parameter] = True
                break

    return detected

# 10. EXTRACT POSSIBLE LAB VALUES

def extract_lab_values(text):

    results = {}

    lines = text.splitlines()

    for parameter, aliases in HEALTH_PARAMETERS.items():

        for line in lines:

            for alias in aliases:

                if re.search(
                    r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])",
                    line,
                    re.IGNORECASE
                ):

                    match = re.search(
                        r"[-+]?\d+(?:\.\d+)?",
                        line
                    )

                    if match:

                        results[parameter] = {
                            "value": match.group(),
                            "source_line": line.strip(),
                            "verified": False
                        }

                    break

            if parameter in results:
                break

    return results

# 11. PRESCRIPTION TEXT PROCESSING

def process_prescription(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return {
        "prescription_lines": lines,
        "requires_manual_verification": True
    }

# 12. REPORT SCANNING API

@app.post("/api/scan-report")
async def scan_report(
    file: UploadFile = File(...),
    document_type: str = Form("laboratory_report")
):

    if document_type not in [
        "laboratory_report",
        "prescription"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Invalid document type"
        )

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Please upload JPG or PNG images only"
        )

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=400,
            detail="File size must be less than 5 MB"
        )

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    try:

        images = preprocess_image(contents)

        extracted_text = extract_text(images)

        if not extracted_text.strip():

            raise HTTPException(
                status_code=422,
                detail="No readable text found. Upload a clearer image."
            )

        detected_parameters = detect_parameters(
            extracted_text
        )

        lab_values = {}

        prescription_data = {}

        if document_type == "laboratory_report":

            lab_values = extract_lab_values(
                extracted_text
            )

        else:

            prescription_data = process_prescription(
                extracted_text
            )

        return {
            "success": True,
            "document_type": document_type,
            "filename": file.filename,
            "extracted_text": extracted_text,
            "detected_parameters": detected_parameters,
            "extracted_values": lab_values,
            "prescription_data": prescription_data,
            "requires_manual_verification": True,
            "message": "Document scanned successfully. Please verify all extracted information."
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )

# 13. HEALTH CHECK API

@app.get("/api/health")
async def health_check():

    return {
        "status": "healthy",
        "message": "Backend connected successfully"
    }