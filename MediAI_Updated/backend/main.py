from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware

import pytesseract
import cv2
import numpy as np

from PIL import Image, ImageOps
import io
import re

import joblib
import pandas as pd

# 1. CREATE FASTAPI APPLICATION

app = FastAPI(
    title="Smart Health Monitoring API",
    description="Health Report and Prescription OCR Backend",
    version="2.0"
)
# Load trained diabetes ML model
diabetes_model = joblib.load(Path(__file__).resolve().parent / "ml/diabetes_model.pkl")

# Load trained heart disease ML model
heart_model = joblib.load(Path(__file__).resolve().parent / "ml/heart_model.pkl")

# Load trained kidney disease ML model
kidney_model = joblib.load(Path(__file__).resolve().parent / "ml/kidney_model.pkl")

liver_model = joblib.load(Path(__file__).resolve().parent / "ml/liver_model.pkl")

breast_cancer_model = joblib.load(Path(__file__).resolve().parent / "ml/breast_cancer_model.pkl")

# 2. ENABLE CORS

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. TESSERACT CONFIGURATION

from report_ocr import SCHEMA, scan_image
from starlette.concurrency import run_in_threadpool

# 4. FILE SIZE LIMIT

MAX_FILE_SIZE = 5 * 1024 * 1024

# 5. HEALTH PARAMETERS

HEALTH_PARAMETERS = {

    # ---------------- DIABETES ----------------
    "glucose": ["glucose", "blood sugar", "fasting glucose",
                "plasma glucose", "blood glucose", "bgr"],
    "blood_pressure": ["blood pressure", "bp", "diastolic blood pressure",
                       "trestbps"],
    "skin_thickness": ["skin thickness", "skinthickness"],
    "insulin": ["insulin", "serum insulin"],
    "bmi": ["bmi", "body mass index"],
    "diabetes_pedigree": ["diabetes pedigree function",
                          "diabetes pedigree"],
    "age": ["patient age", "age"],

    # ---------------- HEART ----------------
    "cholesterol": ["cholesterol", "serum cholesterol", "chol"],
    "hdl": ["hdl"],
    "ldl": ["ldl"],
    "triglycerides": ["triglycerides", "triglyceride"],
    "maximum_heart_rate": ["maximum heart rate", "max heart rate",
                           "thalach"],
    "oldpeak": ["oldpeak", "st depression"],
    "chest_pain": ["chest pain", "cp"],
    "resting_ecg": ["resting ecg", "restecg"],
    "fasting_blood_sugar": ["fasting blood sugar", "fbs"],
    "exercise_angina": ["exercise induced angina", "exang"],
    "slope": ["slope"],
    "ca": ["number of major vessels", "ca"],
    "thal": ["thal"],

    # ---------------- KIDNEY ----------------
    "creatinine": ["creatinine", "serum creatinine", "sc"],
    "urea": ["urea", "blood urea", "blood urea nitrogen", "bu"],
    "specific_gravity": ["specific gravity", "sg"],
    "urine_albumin": ["urine albumin", "albumin", "al"],
    "urine_sugar": ["urine sugar", "sugar", "su"],
    "rbc": ["rbc", "red blood cells", "red blood cell"],
    "pc": ["pus cells", "pus cell"],
    "pcc": ["pus cell clumps", "pus cell clump"],
    "bacteria": ["bacteria", "ba"],
    "sodium": ["serum sodium", "sodium", "sod"],
    "potassium": ["serum potassium", "potassium", "pot"],
    "hemoglobin": ["hemoglobin", "haemoglobin", "hemo"],
    "pcv": ["pcv", "packed cell volume"],
    "wbc": ["wbc", "white blood cells", "total wbc",
            "white blood cell count"],
    "rc": ["red blood cell count", "rbc count"],
    "hypertension": ["hypertension", "htn"],
    "diabetes": ["diabetes", "dm"],
    "coronary_artery_disease": ["coronary artery disease", "cad"],
    "appetite": ["appetite", "appet"],
    "pedal_edema": ["pedal edema", "pe"],
    "anemia": ["anemia", "anaemia", "ane"],

    # ---------------- LIVER ----------------
    "total_protein": ["protein total", "total protein",
                      "total proteins"],
    "albumin": ["albumin"],
    "globulin": ["globulin"],
    "bilirubin": ["bilirubin total", "total bilirubin",
                  "bilirubin"],
    "direct_bilirubin": ["direct bilirubin"],
    "alp": ["alp", "alkaline phosphatase",
            "alkaline phosphotase"],
    "alt": ["alt", "sgpt", "alanine aminotransferase",
            "alamine aminotransferase"],
    "ast": ["ast", "sgot", "aspartate aminotransferase"],
    "gamma_gt": ["gamma gt", "gamma - gt", "ggt"],
    "ag_ratio": ["a/g ratio", "albumin globulin ratio",
                 "albumin and globulin ratio"],

    # ---------------- BREAST CANCER ----------------
    "mean_radius": ["mean radius"],
    "mean_texture": ["mean texture"],
    "mean_perimeter": ["mean perimeter"],
    "mean_area": ["mean area"],
    "mean_smoothness": ["mean smoothness"],
    "mean_compactness": ["mean compactness"],
    "mean_concavity": ["mean concavity"],
    "mean_concave_points": ["mean concave points"],
    "mean_symmetry": ["mean symmetry"],
    "mean_fractal_dimension": ["mean fractal dimension"],

    "radius_error": ["radius error"],
    "texture_error": ["texture error"],
    "perimeter_error": ["perimeter error"],
    "area_error": ["area error"],
    "smoothness_error": ["smoothness error"],
    "compactness_error": ["compactness error"],
    "concavity_error": ["concavity error"],
    "concave_points_error": ["concave points error"],
    "symmetry_error": ["symmetry error"],
    "fractal_dimension_error": ["fractal dimension error"],

    "worst_radius": ["worst radius"],
    "worst_texture": ["worst texture"],
    "worst_perimeter": ["worst perimeter"],
    "worst_area": ["worst area"],
    "worst_smoothness": ["worst smoothness"],
    "worst_compactness": ["worst compactness"],
    "worst_concavity": ["worst concavity"],
    "worst_concave_points": ["worst concave points"],
    "worst_symmetry": ["worst symmetry"],
    "worst_fractal_dimension": ["worst fractal dimension"],

    # ---------------- OTHER BLOOD TESTS ----------------
    "platelets": ["platelets", "platelet count"],
    "vitamin_d": ["vitamin d"],
    "vitamin_b12": ["vitamin b12"],
    "tsh": ["tsh", "thyroid stimulating hormone"],
    "hba1c": ["hba1c", "hb a1c", "glycated hemoglobin"],
    "mcv": ["mcv"],
    "mch": ["mch"],
    "mchc": ["mchc"],
    "rdw": ["rdw", "rbc distribution width"],

    "neutrophil": ["neutrophil", "neutrophils"],
    "neutrophil_absolute": ["neutrophil #"],
    "lymphocytes": ["lymphocytes", "lymphocyte"],
    "lymphocytes_absolute": ["lymphocytes #"],
    "monocytes": ["monocytes", "monocyte"],
    "monocytes_absolute": ["monocytes #"],
    "eosinophils": ["eosinophils", "eosinophil"],
    "eosinophils_absolute": ["eosinophils #"],
    "basophils": ["basophils", "basophil"],
    "basophils_absolute": ["basophils #"],

    "esr": ["esr", "erythrocyte sedimentation rate"]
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

    if not data or not data.get("text"):
        return results

    words = []

    # 1. Collect OCR words and their positions
    for i, raw_word in enumerate(data["text"]):

        word = str(raw_word).strip()

        if not word:
            continue

        words.append({
            "text": word,
            "x": int(data["left"][i]),
            "y": int(data["top"][i])
        })

    if not words:
        return results

    # 2. Detect available column headings
    result_x = None
    unit_x = None

    for word in words:

        label = word["text"].lower().strip(" :.")

        if label in ("result", "results", "value", "observed", "observation"):
            result_x = word["x"]

        elif label in ("unit", "units"):
            unit_x = word["x"]

    # 3. Prepare parameter aliases
    aliases_list = []

    for parameter, aliases in HEALTH_PARAMETERS.items():

        for alias in aliases:

            if alias:
                aliases_list.append((parameter, str(alias)))

    aliases_list.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    # 4. Group words into visual rows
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

    # 5. Match parameter names and extract result values
    number_pattern = re.compile(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    )

    for row in rows:

        row_words = sorted(
            row["words"],
            key=lambda item: item["x"]
        )

        full_text = " ".join(
            word["text"] for word in row_words
        )

        # Find the parameter name
        matched_parameter = None
        matched_end = None

        for parameter, alias in aliases_list:

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
            )

            match = re.search(
                pattern,
                full_text,
                re.IGNORECASE
            )

            if match:
                matched_parameter = parameter
                matched_end = match.end()
                break

        if not matched_parameter:
            continue

        if matched_parameter in results:
            continue

        # Find the approximate position after the parameter name
        char_position = 0
        parameter_end_x = None

        for word in row_words:

            word_start = char_position
            word_end = word_start + len(word["text"])

            if word_end >= matched_end:
                parameter_end_x = word["x"]
                break

            char_position = word_end + 1

        if parameter_end_x is None:
            continue

        # 6. Identify numeric values
        candidates = []

        for word in row_words:

            if word["x"] <= parameter_end_x:
                continue

            # If a Result/Value heading exists, use its position
            if result_x is not None:
                if word["x"] < result_x - 150:
                    continue

            # If a Unit column exists, do not read beyond it
            if unit_x is not None:
                if word["x"] >= unit_x:
                    continue

            numeric_text = word["text"].replace(",", "")

            if number_pattern.fullmatch(numeric_text):
                candidates.append(numeric_text)

        # Save only when exactly one numeric result is found
        if len(candidates) == 1:

            results[matched_parameter] = {
                "value": candidates[0],
                "source_line": full_text,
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
    document_type: str = Form("laboratory_report"),
    module: str = Form("diabetes")
):
    if document_type not in ["laboratory_report", "prescription"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid document type"
        )

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload JPG or PNG images only"
        )

    contents = await file.read(MAX_FILE_SIZE + 1)
    if not contents or len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, "Upload a non-empty image of at most 5 MB")
    if module not in SCHEMA:
        raise HTTPException(400, "Select a supported disease module")
    try:
        values, patient, text = await run_in_threadpool(scan_image, contents, module)
        if not text.strip():
            raise HTTPException(422, "No readable text found")
        if document_type == "prescription":
            return {"success": True, "document_type": document_type, "filename": file.filename,
                    "extracted_text": text, "prescription_data": process_prescription(text),
                    "requires_manual_verification": True}
        return {"success": True, "module": module, "document_type": document_type,
                "filename": file.filename, "extracted_values": values, "patient": patient,
                "missing_fields": [k for k in SCHEMA[module] if k not in values],
                "requires_manual_verification": True}
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        if isinstance(exc, pytesseract.TesseractNotFoundError):
            raise HTTPException(503, "Tesseract not installed or not configured") from exc
        raise HTTPException(422, "Unreadable or unsupported image") from exc
    except RuntimeError as exc:
        raise HTTPException(503, "OCR timed out or failed; try a clearer image") from exc
    except Exception as exc:
        raise HTTPException(500, "OCR processing failed") from exc


# 13. HEALTH CHECK API

@app.get("/api/health")
async def health_check():

    return {
        "status": "healthy",
        "message": "Backend connected successfully"
    }

@app.post("/api/predict-diabetes")
async def predict_diabetes(
    pregnancies: int = Form(...),
    glucose: float = Form(...),
    blood_pressure: float = Form(...),
    skin_thickness: float = Form(...),
    insulin: float = Form(...),
    bmi: float = Form(...),
    diabetes_pedigree_function: float = Form(...),
    age: int = Form(...)
):
    try:
        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree_function,
            "Age": age
        }])

        prediction = int(diabetes_model.predict(input_data)[0])

        probability = float(
            diabetes_model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": prediction,
            "risk_probability": round(probability * 100, 2),
            "message": (
                "Higher predicted diabetes risk"
                if prediction == 1
                else "Lower predicted diabetes risk"
            ),
            "notice": "This is an experimental ML estimate, not a medical diagnosis."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict-heart")
async def predict_heart(
    age: int = Form(...),
    sex: int = Form(...),
    cp: int = Form(...),
    trestbps: float = Form(...),
    chol: float = Form(...),
    fbs: int = Form(...),
    restecg: int = Form(...),
    thalach: float = Form(...),
    exang: int = Form(...),
    oldpeak: float = Form(...),
    slope: int = Form(...),
    ca: float = Form(...),
    thal: float = Form(...)
):
    try:
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = int(heart_model.predict(input_data)[0])

        probability = float(
            heart_model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": prediction,
            "risk_probability": round(probability * 100, 2),
            "message": (
                "Higher predicted heart disease risk"
                if prediction == 1
                else "Lower predicted heart disease risk"
            ),
            "notice": "Experimental ML estimate only. Not a medical diagnosis."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/api/predict-kidney")
async def predict_kidney(
    age: float = Form(...),
    bp: float = Form(...),
    sg: float = Form(...),
    al: float = Form(...),
    su: float = Form(...),
    rbc: str = Form(...),
    pc: str = Form(...),
    pcc: str = Form(...),
    ba: str = Form(...),
    bgr: float = Form(...),
    bu: float = Form(...),
    sc: float = Form(...),
    sod: float = Form(...),
    pot: float = Form(...),
    hemo: float = Form(...),
    pcv: float = Form(...),
    wc: float = Form(...),
    rc: float = Form(...),
    htn: str = Form(...),
    dm: str = Form(...),
    cad: str = Form(...),
    appet: str = Form(...),
    pe: str = Form(...),
    ane: str = Form(...)
):
    try:
        input_data = pd.DataFrame([{
            "age": age,
            "bp": bp,
            "sg": sg,
            "al": al,
            "su": su,
            "rbc": rbc.strip().lower(),
            "pc": pc.strip().lower(),
            "pcc": pcc.strip().lower(),
            "ba": ba.strip().lower(),
            "bgr": bgr,
            "bu": bu,
            "sc": sc,
            "sod": sod,
            "pot": pot,
            "hemo": hemo,
            "pcv": pcv,
            "wc": wc,
            "rc": rc,
            "htn": htn.strip().lower(),
            "dm": dm.strip().lower(),
            "cad": cad.strip().lower(),
            "appet": appet.strip().lower(),
            "pe": pe.strip().lower(),
            "ane": ane.strip().lower()
        }])

        prediction = int(kidney_model.predict(input_data)[0])

        probability = float(
            kidney_model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": prediction,
            "risk_probability": round(probability * 100, 2),
            "message": (
                "Higher predicted kidney disease risk"
                if prediction == 1
                else "Lower predicted kidney disease risk"
            ),
            "notice": "Experimental ML estimate only. Not a medical diagnosis."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict-liver")
async def predict_liver(
    age: float = Form(...),
    gender: str = Form(...),
    total_bilirubin: float = Form(...),
    direct_bilirubin: float = Form(...),
    alkaline_phosphotase: float = Form(...),
    alamine_aminotransferase: float = Form(...),
    aspartate_aminotransferase: float = Form(...),
    total_proteins: float = Form(...),
    albumin: float = Form(...),
    albumin_and_globulin_ratio: float = Form(...)
):
    try:
        input_data = pd.DataFrame([{
            "Age": age,
            "Gender": gender.strip().capitalize(),
            "Total_Bilirubin": total_bilirubin,
            "Direct_Bilirubin": direct_bilirubin,
            "Alkaline_Phosphotase": alkaline_phosphotase,
            "Alamine_Aminotransferase": alamine_aminotransferase,
            "Aspartate_Aminotransferase": aspartate_aminotransferase,
            "Total_Protiens": total_proteins,
            "Albumin": albumin,
            "Albumin_and_Globulin_Ratio": albumin_and_globulin_ratio
        }])

        prediction = int(liver_model.predict(input_data)[0])
        probability = liver_model.predict_proba(input_data)[0][1] * 100

        return {
            "prediction": prediction,
            "risk_probability": round(float(probability), 2),
            "message": (
                "Higher predicted liver disease risk"
                if prediction == 1
                else "Lower predicted liver disease risk"
            ),
            "notice": "Experimental ML estimate only. Not a medical diagnosis."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict-breast-cancer")
async def predict_breast_cancer(
    mean_radius: float = Form(...),
    mean_texture: float = Form(...),
    mean_perimeter: float = Form(...),
    mean_area: float = Form(...),
    mean_smoothness: float = Form(...),
    mean_compactness: float = Form(...),
    mean_concavity: float = Form(...),
    mean_concave_points: float = Form(...),
    mean_symmetry: float = Form(...),
    mean_fractal_dimension: float = Form(...),
    radius_error: float = Form(...),
    texture_error: float = Form(...),
    perimeter_error: float = Form(...),
    area_error: float = Form(...),
    smoothness_error: float = Form(...),
    compactness_error: float = Form(...),
    concavity_error: float = Form(...),
    concave_points_error: float = Form(...),
    symmetry_error: float = Form(...),
    fractal_dimension_error: float = Form(...),
    worst_radius: float = Form(...),
    worst_texture: float = Form(...),
    worst_perimeter: float = Form(...),
    worst_area: float = Form(...),
    worst_smoothness: float = Form(...),
    worst_compactness: float = Form(...),
    worst_concavity: float = Form(...),
    worst_concave_points: float = Form(...),
    worst_symmetry: float = Form(...),
    worst_fractal_dimension: float = Form(...)
):
    try:
        input_data = pd.DataFrame([{
            "mean radius": mean_radius,
            "mean texture": mean_texture,
            "mean perimeter": mean_perimeter,
            "mean area": mean_area,
            "mean smoothness": mean_smoothness,
            "mean compactness": mean_compactness,
            "mean concavity": mean_concavity,
            "mean concave points": mean_concave_points,
            "mean symmetry": mean_symmetry,
            "mean fractal dimension": mean_fractal_dimension,
            "radius error": radius_error,
            "texture error": texture_error,
            "perimeter error": perimeter_error,
            "area error": area_error,
            "smoothness error": smoothness_error,
            "compactness error": compactness_error,
            "concavity error": concavity_error,
            "concave points error": concave_points_error,
            "symmetry error": symmetry_error,
            "fractal dimension error": fractal_dimension_error,
            "worst radius": worst_radius,
            "worst texture": worst_texture,
            "worst perimeter": worst_perimeter,
            "worst area": worst_area,
            "worst smoothness": worst_smoothness,
            "worst compactness": worst_compactness,
            "worst concavity": worst_concavity,
            "worst concave points": worst_concave_points,
            "worst symmetry": worst_symmetry,
            "worst fractal dimension": worst_fractal_dimension
        }])

        prediction = int(breast_cancer_model.predict(input_data)[0])

        probabilities = breast_cancer_model.predict_proba(input_data)[0]

        # Dataset class 0 = Malignant, class 1 = Benign
        malignant_index = list(breast_cancer_model.classes_).index(0)
        malignant_probability = float(probabilities[malignant_index]) * 100

        return {
            "prediction": prediction,
            "result": "Malignant" if prediction == 0 else "Benign",
            "malignant_risk_probability": round(malignant_probability, 2),
            "notice": "Experimental ML estimate only. Not a medical diagnosis."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



