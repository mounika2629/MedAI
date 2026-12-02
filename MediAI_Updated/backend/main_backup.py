from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import pytesseract
from PIL import Image, ImageOps, ImageEnhance
import io
import re

# ----------------------------------
# 1. CREATE FASTAPI APPLICATION
# ----------------------------------

app = FastAPI(
    title="Smart Health Monitoring API",
    description="Health Report and Prescription OCR Backend",
    version="1.0"
)

# ----------------------------------
# 2. ENABLE CORS
# ----------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------
# 3. TESSERACT OCR CONFIGURATION
# ----------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# ----------------------------------
# 4. FILE SIZE LIMIT
# ----------------------------------

MAX_FILE_SIZE = 5 * 1024 * 1024

# ----------------------------------
# 5. HEALTH PARAMETERS
# ----------------------------------

HEALTH_PARAMETERS = [
    "glucose",
    "blood sugar",
    "hemoglobin",
    "haemoglobin",
    "cholesterol",
    "hdl",
    "ldl",
    "triglycerides",
    "creatinine",
    "urea",
    "platelets",
    "wbc",
    "rbc",
    "vitamin d",
    "vitamin b12",
    "tsh",
    "systolic",
    "diastolic",
    "blood pressure",
    "heart rate",
    "bmi"
]

# ----------------------------------
# 6. HOME API
# ----------------------------------

@app.get("/")
async def home():
    return {
        "message": "Smart Health Monitoring API is running!"
    }

# ----------------------------------
# 7. OCR SCAN REPORT API
# ----------------------------------

@app.post("/api/scan-report")
async def scan_report(
    file: UploadFile = File(...),
    document_type: str = "laboratory_report"
):

    # Validate document type
    if document_type not in [
        "laboratory_report",
        "prescription"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Invalid document type"
        )

    # Validate file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload JPG or PNG images only"
        )

    # Read uploaded image
    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="File size must be less than 5 MB"
        )

    try:
        # Open image
        image = Image.open(io.BytesIO(contents))

        # Correct image orientation
        image = ImageOps.exif_transpose(image)

        # Convert to grayscale
        image = image.convert("L")

        # Improve image quality
        image = ImageEnhance.Contrast(image).enhance(2)

        # Extract text using OCR
        extracted_text = pytesseract.image_to_string(
            image,
            config="--psm 6"
        )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text found. Please upload a clearer image."
            )

        # Find health parameters
        detected_parameters = {}

        for parameter in HEALTH_PARAMETERS:

            pattern = re.compile(
                re.escape(parameter),
                re.IGNORECASE
            )

            if pattern.search(extracted_text):
                detected_parameters[parameter] = True

        # Return response
        return {
            "success": True,
            "document_type": document_type,
            "filename": file.filename,
            "extracted_text": extracted_text,
            "detected_parameters": detected_parameters,
            "message": "Document scanned successfully"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )

# ----------------------------------
# 8. HEALTH CHECK API
# ----------------------------------

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "message": "Backend connected successfully"
    }