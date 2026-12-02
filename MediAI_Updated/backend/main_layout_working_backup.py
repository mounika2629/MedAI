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
    "glucose": ["glucose", "blood sugar", "fasting glucose"],
    "hemoglobin": ["hemoglobin", "haemoglobin"],
    "cholesterol": ["cholesterol"],
    "hdl": ["hdl"],
    "ldl": ["ldl"],
    "triglycerides": ["triglycerides"],
    "creatinine": ["creatinine"],
    "urea": ["urea"],
    "platelets": ["platelets", "platelet count"],
    "wbc": ["wbc", "white blood cells", "total wbc"],
    "rbc": ["rbc", "red blood cells"],
    "vitamin_d": ["vitamin d"],
    "vitamin_b12": ["vitamin b12"],
    "tsh": ["tsh"],
    "hba1c": ["hba1c", "hb a1c"],
    "pcv": ["pcv", "packed cell volume"],
    "mcv": ["mcv"],
    "mch": ["mch"],
    "mchc": ["mchc"],
    "rdw": ["rdw", "rbc distribution width"],
    
"neutrophil": ["neutrophil"],
"neutrophil_absolute": ["neutrophil #"],
"lymphocytes": ["lymphocytes"],
"lymphocytes_absolute": ["lymphocytes #"],
"monocytes": ["monocytes"],
"monocytes_absolute": ["monocytes #"],
"eosinophils": ["eosinophils"],
"eosinophils_absolute": ["eosinophils #"],
"basophils": ["basophils"],
"basophils_absolute": ["basophils #"],

    "esr": ["esr"],
    "total_protein": ["protein total", "total protein"],
    "albumin": ["albumin"],
    "globulin": ["globulin"],
    "bilirubin": ["bilirubin total", "total bilirubin"],
    "alp": ["alp"],
    "alt": ["alt"],
    "ast": ["ast"],
    "gamma_gt": ["gamma gt", "gamma - gt", "ggt"],
    "ag_ratio": ["a/g ratio"],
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

    # Enlarge the image for better text recognition
    height, width = gray.shape

    enlarged = cv2.resize(
        gray,
        (width * 2, height * 2),
        interpolation=cv2.INTER_CUBIC
    )

    # Remove noise
    denoised = cv2.fastNlMeansDenoising(
        enlarged,
        None,
        10,
        7,
        21
    )

    # Improve local contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # Create a clean black-and-white version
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

        for psm in [6, 11, 4]:

            config = f"--oem 3 --psm {psm}"

            data = pytesseract.image_to_data(
                image,
                config=config,
                output_type=pytesseract.Output.DICT
            )

            confidences = []

            for confidence, word in zip(
                data["conf"],
                data["text"]
            ):
                if word.strip():
                    try:
                        value = float(confidence)

                        if value >= 0:
                            confidences.append(value)

                    except ValueError:
                        continue

            average_confidence = (
                sum(confidences) / len(confidences)
                if confidences else 0
            )

            text = pytesseract.image_to_string(
                image,
                config=config
            )

            score = average_confidence + len(text.strip()) * 0.01

            if text.strip() and score > best_score:
                best_score = score
                best_text = text

    return best_text

def extract_text_with_layout(images):

    best_data = None
    best_score = -1

    for image in images:

        for psm in [6, 11, 4]:

            config = f"--oem 3 --psm {psm}"

            data = pytesseract.image_to_data(
                image,
                config=config,
                output_type=pytesseract.Output.DICT
            )

            confidences = []

            for confidence, word in zip(
                data["conf"],
                data["text"]
            ):

                if word.strip():

                    try:
                        value = float(confidence)

                        if value >= 0:
                            confidences.append(value)

                    except ValueError:
                        continue

            average_confidence = (
                sum(confidences) / len(confidences)
                if confidences else 0
            )

            score = average_confidence + len(confidences) * 0.01

            if confidences and score > best_score:

                best_score = score
                best_data = data

    return best_data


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

    # Match the longest parameter names first
    aliases_list = []

    for parameter, aliases in HEALTH_PARAMETERS.items():
        for alias in aliases:
            aliases_list.append((parameter, alias))

    aliases_list.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    def find_parameter(line):

        for parameter, alias in aliases_list:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, line, re.IGNORECASE):
                return parameter

        return None

    def save_value(parameter, value, source_line):

        if parameter not in results:

            results[parameter] = {
                "value": value,
                "source_line": source_line.strip(),
                "verified": False,
                "requires_review": True
            }

    # Read pipe-separated table rows
    for index, line in enumerate(lines):

        if "|" not in line:
            continue

        cells = [
            cell.strip()
            for cell in line.split("|")
        ]

        for cell_index, cell in enumerate(cells):

            parameter = find_parameter(cell)

            if not parameter:
                continue

            if cell_index + 1 < len(cells):

                result_cell = cells[cell_index + 1]

                match = re.fullmatch(
                    r"([-+]?\d+(?:\.\d+)?)",
                    result_cell
                )

                if match:
                    value = match.group(1)

                    digits = value.replace(
                        "-", ""
                    ).replace("+", "").replace(".", "")

                    if len(digits) >= 2:
                        save_value(
                            parameter,
                            value,
                            line
                        )

    # Read reports where names and values
    # appear on separate OCR lines
    for index, line in enumerate(lines):

        parameter = find_parameter(line.strip())

        if not parameter:
            continue

        # Skip if already extracted
        if parameter in results:
            continue

        
        # Find the next non-empty line
        for next_index in range(index + 1, len(lines)):

            next_line = lines[next_index].strip()

            if not next_line:
                continue

            match = re.fullmatch(
                r"([-+]?\d+(?:\.\d+)?)",
                next_line
            )

            if not match:
                break

            value = match.group(1)

            digits = value.replace(
                "-", ""
            ).replace("+", "").replace(".", "")

            if len(digits) < 2:
                break

            # Check the next non-empty line
            following_line = ""

            for following_index in range(next_index + 1, len(lines)):

                following_line = lines[following_index].strip()

                if following_line:
                    break

            # Reference ranges commonly appear as two
            # consecutive numeric values.
            following_is_number = bool(
                re.fullmatch(
                    r"[-+]?\d+(?:\.\d+)?",
                    following_line
                )
            )

            if parameter == "ag_ratio" or (
                following_line and not following_is_number
            ):
                save_value(
                    parameter,
                    value,
                    line + " -> " + next_line
                )

            break

        

    return results
    

def extract_lab_values_with_layout(data):

    results = {}

    if not data:
        return results

    words = []

    # 1. Collect OCR words and their positions
    for i, raw_word in enumerate(data["text"]):

        word = raw_word.strip()

        if not word:
            continue

        words.append({
            "text": word,
            "x": int(data["left"][i]),
            "y": int(data["top"][i])
        })

    # 2. Find Result and Unit column positions
    result_x = None
    unit_x = None

    for word in words:

        label = word["text"].lower().strip(" :.")

        if label == "result":
            result_x = word["x"]

        elif label == "unit":
            unit_x = word["x"]

    # Do not guess if column headings are missing
    if result_x is None or unit_x is None:
        return results

    if unit_x <= result_x:
        return results

    result_min = result_x - 150
    result_max = unit_x - 30

    # 3. Prepare parameter names
    aliases_list = []

    for parameter, aliases in HEALTH_PARAMETERS.items():

        for alias in aliases:
            aliases_list.append((parameter, alias))

    aliases_list.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    # 4. Group words into approximate visual rows
    rows = []

    for word in sorted(words, key=lambda item: item["y"]):

        matching_row = None

        for row in reversed(rows):

            if abs(word["y"] - row["y"]) <= 18:
                matching_row = row
                break

            if word["y"] - row["y"] > 18:
                break

        if matching_row is None:

            rows.append({
                "y": word["y"],
                "words": [word]
            })

        else:
            matching_row["words"].append(word)

    # 5. Identify parameter names and their result values
    for row in rows:

        row_words = sorted(
            row["words"],
            key=lambda item: item["x"]
        )

        label_text = " ".join(
            word["text"]
            for word in row_words
            if word["x"] < result_min
        )

        parameter = None

        for param, alias in aliases_list:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, label_text, re.IGNORECASE):
                parameter = param
                break

        if not parameter:
            continue

        # 6. Read numbers from the Result column
        candidates = []

        for word in row_words:

            if not (result_min <= word["x"] <= result_max):
                continue

            if re.fullmatch(
                r"[-+]?\d+(?:\.\d+)?",
                word["text"]
            ):
                candidates.append(word["text"])

        # Save only when exactly one result is found
        if len(candidates) == 1 and parameter not in results:

            results[parameter] = {
                "value": candidates[0],
                "source_line": " ".join(
                    word["text"] for word in row_words
                ),
                "verified": False,
                "requires_review": True
            }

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
        layout_data = extract_text_with_layout(images)
        if layout_data:
            print("\n--- REPORT LAYOUT DETAILS ---")
            for i, word in enumerate(layout_data["text"]):
                word = word.strip()
                if word:
                    print(
                        word,
                        "X:", layout_data["left"][i],
                        "Y:", layout_data["top"][i]
                    )
                    layout_lab_values = extract_lab_values_with_layout(layout_data)
                    print("\n--- LAYOUT EXTRACTED VALUES ---")
                    print(layout_lab_values)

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
            lab_values = extract_lab_values_with_layout(
                layout_data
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