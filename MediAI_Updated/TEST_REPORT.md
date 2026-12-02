# Scanner regression report

## Scope
Recovered project source, scanner-specific UI, backend OCR, prediction input mapping. Five model binaries regenerated in an earlier testing step were included because the original archive available in this session is truncated. Training scripts and datasets remain unchanged. No live Supabase calls or authentication tests performed.

## Executed checks
Python syntax compilation for backend files: PASS. Node syntax checks for inline frontend JavaScript: PASS.

FastAPI TestClient tests executed with Tesseract 5.5.0 and scikit-learn 1.8.0. All four test methods passed, including all five fixture subtests. Every extracted report field and demographic matched the fixture. Each manual payload and OCR-derived payload was submitted to the same existing model endpoint; the complete responses matched.

| Module | Report form fields matched | Manual score | Scanned score | Status |
|---|---:|---:|---:|---|
| Diabetes | 7/7 + age | 85.50% | 85.50% | PASS |
| Heart | 11/11 + age/gender | 97.63% | 97.63% | PASS |
| Liver | 8/8 + age/gender | 95.00% | 95.00% | PASS |
| Kidney | 23/23 + age | 100.00% | 100.00% | PASS |
| Breast cancer | 30/30 | 97.08% | 97.08% | PASS |

Other executed API checks: invalid bytes, empty file, invalid type, oversized upload, wrong disease (missing fields), ambiguous single blood pressure, unsupported unit, glucose conversion, numeric dropdown normalization — PASS.

Diabetes extracted: pregnancies 2, glucose 168, BP 86 (original 138/86), skin thickness 32, insulin 145, BMI 31.4, DPF 0.627, report age 50/gender Female.

## Browser verification
An automated Chromium smoke test was attempted. The environment's browser blocked navigation to the local frontend with `net::ERR_BLOCKED_BY_ADMINISTRATOR`. Therefore live UI behavior, click handling, file downloads, demographic blocking, and DOM-to-prediction integration are not marked as browser-tested. The optional browser test is included for local execution. No Windows-specific runtime verification was performed.

## Remaining work
Verify the scanner modal in your own browser, including preview/download, apply, missing fields, invalid uploads, backend shutdown, mobile view, and manual/scanned prediction parity. Verify real report layouts separately using de-identified data only. Existing cloud security and auth are outside this scanner patch scope.
