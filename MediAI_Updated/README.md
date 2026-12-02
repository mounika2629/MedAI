# MediAI — Updated local project

Academic ML screening demonstration. Not a clinical diagnosis tool. Use synthetic reports only for testing.

## What changed
- The active frontend is `frontend/home.html`. The scanner uses FastAPI at `POST /api/scan-report`, not Claude or browser Tesseract.js.
- The scanner opens as a responsive dialog: select disease, upload or drop original PNG/JPG, view uncropped preview, download original, scan, review results and apply to the existing form.
- Extracted values and their original values/units are listed. Missing fields are cleared, not replaced by defaults. No automatic prediction or profile changes. Mismatched age or gender blocks application. Use a matching synthetic patient profile for QA.
- The disease-specific parser uses OCR word coordinates and explicit Result/Unit/Reference columns, preserves decimals, validates categories, handles supported unit conversions, and ignores conflicting or ambiguous data. It does not require a Claude account.
- Existing `runMod()` sends both manual and scanned form values to the same prediction endpoints. Dropdown validation and duplicate risk percentage conversion fixed.
- Authentication, Supabase configuration, profile persistence, history integration, original training scripts and datasets retained from the recovered source. The active project does not need Node/npm.

## Important recovery note
The uploaded ZIP was truncated in this session; its central directory and original model binaries could not be read. This package is a reconstruction using source files preserved from the earlier review, and five model binaries previously regenerated from the original training scripts/datasets with scikit-learn 1.8.0. The original model binaries are NOT verified identical. If you still have the original working model binaries, preserve them and substitute those in `backend/ml/` if you need identical predictions; use their compatible scikit-learn version. Do not load untrusted pickle files. Old backup HTML/Python files are retained for reference only. The Windows `.venv` was omitted because virtual environments are not portable.

## Windows setup (PowerShell)
1. Extract `MediAI_Updated.zip` and open the extracted `MediAI_Updated` folder in VS Code.
2. Install Python 3.11 or 3.12 (64-bit). Install Tesseract OCR separately, typically at `C:\Program Files\Tesseract-OCR\tesseract.exe`. Confirm:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
```

If Tesseract is installed elsewhere, set `$env:TESSERACT_CMD = "C:\path\to\tesseract.exe"` in the backend terminal. The code otherwise searches PATH and the typical Windows installation path. Linux: install `tesseract-ocr` using the OS package manager.

### Terminal 1 — backend (from project root)
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
If PowerShell blocks activation, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000` instead.

- Backend health: http://127.0.0.1:8000/api/health
- Swagger: http://127.0.0.1:8000/docs

### Terminal 2 — frontend (from project root, NOT backend)
```powershell
py -3.11 -m http.server 5500 --bind 127.0.0.1
```
Open **http://127.0.0.1:5500/frontend/home.html**. Do not use older `index.html` or `home_backup.html` for testing. Login via your existing Supabase account (internet required). No new database migration is required for the scanner. Supabase service availability and access policies have not been tested.

## Test the scanner
1. Use a synthetic test account with age 50 and gender Female. Existing profile editing/authentication is unchanged; if your account has age 21 use a new test account with matching demographics rather than altering real patient details.
2. Choose Diabetes in the disease sidebar, then click Scan report.
3. Upload `test_reports/diabetes_test.png`. Click View report to see the full image, Download original to download it, and Scan report to run backend OCR.
4. Expect 7/7 report fields: pregnancies 2, glucose 168, diastolic BP 86, skin thickness 32, insulin 145, BMI 31.4, DPF 0.627. Age 50 is from matching profile.
5. Check the review checkbox and apply. Verify the form, then click Run Diabetes Risk Analysis and confirm. The regenerated model returns 85.5%, displayed as 86% by the existing rounding UI.
6. Enter the same values manually and run again. Scores must match for the same model.
7. Repeat using the other four PNGs. `test_reports/expected_inputs.json` lists exact model inputs.

## Automated tests
From project root (backend venv activated):
```powershell
python -m pip install httpx
python tests/test_scanner.py
```
Optional local browser smoke test (ports 8000 and 5500 must be free):
```powershell
python -m pip install playwright
python -m playwright install chromium
python tests/test_browser.py
```
This test uses an isolated synthetic browser session and mocks cloud history writes; it does not modify your live Supabase data. See `TEST_REPORT.md` for executed checks and limitations.

## Known limitations
- The OCR parser is intentionally conservative: it recognizes supported disease labels in tables with clear result headers and units. Unrecognized layouts, unsupported units, poor images and ambiguous values remain missing. It is not a universal medical-report reader. Multiple reports can be manually reconciled; automatic multi-report merging/PDF parsing is not implemented.
- For the kidney test fixture, a paired BP is mapped to the diastolic number; confirm the measurement convention for the original model before real use. Model probabilities are not clinically calibrated risk estimates.
- Reports are temporarily held by the scanner in the browser, sent to the local FastAPI backend and not saved as image files by the new scanner. Download returns the original uploaded image; report images are cleared on close. Existing prediction history/Supabase behavior remains unchanged.
- Backend authentication/CORS and cloud access policies were deliberately not redesigned. Keep both servers bound to localhost. Do not deploy or upload real patient data without security/privacy review.
