import io
import re
import joblib
import pandas as pd
import numpy as np
import pdfplumber
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="CKD Diagnosis API")

# --- 1. Enable CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. Configuration & Constants ---
CORE_FEATURES = ['age', 'gender', 'cr', 'ua', 'ca', 'na', 'k', 'cl', 'al', 'pr']
rate_mapping = {'L': 0, 'M': 1, 'H': 2, 'N': -1}
reverse_rate_mapping = {0: 'L', 1: 'M', 2: 'H'}

# Minimum number of lab fields that must be found in the PDF.
# At least: age + gender + creatinine (3 core fields) must be present.
# Raise this number if you want stricter validation.
MIN_REQUIRED_FIELDS = 3

# The most critical fields — if NONE of these are found,
# it's almost certainly not a medical report.
CRITICAL_FIELDS = ['cr', 'na', 'k']  # Creatinine, Sodium, Potassium

# --- 3. Load Models ---
try:
    diag_model = joblib.load('ckd_diagnosis_model_rf_egfr.pkl')
    sev_model = joblib.load('ckd_severity_model_rf_egfr.pkl')
    print("[INFO] Models loaded successfully.")
except Exception as e:
    print(f"[ERROR] Could not load models: {e}")

# --- 4. PDF Parsing Logic ---
def parse_pdf_to_dict(file_bytes):
    """
    Extracts clinical data from PDF bytes using Regex.
    Returns a dict of found values + NaN for missing ones.
    """
    extracted_values = {}
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = ""
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"

        # Regex for Age and Gender
        age_match = re.search(r'(Age|Age/Sex):\s*(\d+)', text, re.IGNORECASE)
        gender_match = re.search(
            r'(Gender|Sex):\s*(Female|Male|F|M)|Age/Sex:.?/\s(F|M)',
            text, re.IGNORECASE
        )

        if age_match:
            extracted_values['age'] = float(age_match.group(2))
        if gender_match:
            g_val = [g for g in gender_match.groups() if g is not None][-1]
            extracted_values['gender'] = g_val[0].upper()

        # Mapping for blood/urine results
        result_mapping = {
            'Creatinine': 'cr', 'Uric Acid': 'ua', 'Calcium': 'ca',
            'Sodium': 'na', 'Potassium': 'k', 'Chloride': 'cl',
            'Albumin': 'al', 'Total Protein': 'pr',
        }

        for report_name, model_var in result_mapping.items():
            match = re.search(
                r'{}.*?(\d+\.?\d+)'.format(re.escape(report_name)),
                text, re.IGNORECASE
            )
            if match:
                extracted_values[model_var] = float(match.group(1))

        # Fill missing features with NaN for the model pipeline imputer
        for feature in CORE_FEATURES:
            if feature not in extracted_values:
                extracted_values[feature] = np.nan

        return extracted_values, text  # also return raw text for validation

    except Exception as e:
        print(f"Parsing error: {e}")
        return None, None


# --- 5. Validation Logic ---
def validate_medical_pdf(extracted_values: dict) -> tuple[bool, str]:
    """
    Checks if the PDF contains enough real medical data to make a prediction.
    Returns (is_valid, reason_if_invalid).
    """
    # Count how many fields were actually extracted (non-NaN)
    found_fields = [
        k for k, v in extracted_values.items()
        if not (isinstance(v, float) and np.isnan(v))
    ]
    found_count = len(found_fields)

    print(f"[VALIDATION] Fields found: {found_fields} ({found_count}/{len(CORE_FEATURES)})")

    # Rule 1: Must have at least MIN_REQUIRED_FIELDS extracted
    if found_count < MIN_REQUIRED_FIELDS:
        return False, (
            f"Only {found_count} field(s) were extracted from this PDF. "
            f"At least {MIN_REQUIRED_FIELDS} medical lab values are required. "
            f"Please upload a valid medical lab report."
        )

    # Rule 2: At least one critical lab field must be present
    critical_found = [f for f in CRITICAL_FIELDS if f in found_fields]
    if len(critical_found) == 0:
        return False, (
            "This PDF does not appear to contain kidney-related lab results "
            "(Creatinine, Sodium, or Potassium were not found). "
            "Please upload a valid kidney function test report."
        )

    return True, ""


# --- 6. API Endpoints ---

@app.get("/")
def read_root():
    return {"message": "CKD Prediction API is running. Go to /docs for Swagger UI."}


@app.post("/predict")
async def predict_ckd(file: UploadFile = File(...)):
    """
    Accepts a PDF file, parses it, validates it, and returns CKD Diagnosis and Severity.
    Rejects non-medical PDFs with a clear error message.
    """
    # Verify file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # 1. Read file bytes
    pdf_bytes = await file.read()

    # 2. Extract Data
    data_dict, raw_text = parse_pdf_to_dict(pdf_bytes)

    if data_dict is None:
        raise HTTPException(status_code=500, detail="Failed to parse PDF content.")

    # 3. ── VALIDATION GATE ─────────────────────────────────────────
    # Reject the PDF if it doesn't contain enough medical data.
    # This prevents random PDFs from getting a "Low Risk" result.
    is_valid, validation_error = validate_medical_pdf(data_dict)

    if not is_valid:
        raise HTTPException(
            status_code=422,   # 422 Unprocessable Entity — valid PDF, invalid content
            detail={
                "error": "invalid_medical_pdf",
                "message": validation_error,
                "fields_found": [
                    k for k, v in data_dict.items()
                    if not (isinstance(v, float) and np.isnan(v))
                ],
                "fields_missing": [
                    k for k, v in data_dict.items()
                    if isinstance(v, float) and np.isnan(v)
                ],
            }
        )
    # ─────────────────────────────────────────────────────────────────

    # 4. Prepare Data for Model
    input_df = pd.DataFrame([data_dict], columns=CORE_FEATURES)

    try:
        # 5. Tier 1 Prediction (Diagnosis)
        diag_pred = int(diag_model.predict(input_df)[0])
        diagnosis_status = "Yes CKD" if diag_pred == 1 else "No CKD"

        # 6. Tier 2 Prediction (Severity) — only if CKD detected
        severity_rate = "N/A"
        if diag_pred == 1:
            sev_pred = int(sev_model.predict(input_df)[0])
            severity_rate = reverse_rate_mapping.get(sev_pred, "Unknown")

        # 7. Return Response
        return {
            "prediction": {
                "has_ckd": bool(diag_pred),
                "diagnosis_label": diagnosis_status,
                "severity_label": severity_rate,
            },
            "extracted_data": {
                k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                for k, v in data_dict.items()
            },
            "validation": {
                "fields_found_count": len([
                    k for k, v in data_dict.items()
                    if not (isinstance(v, float) and np.isnan(v))
                ]),
                "total_fields": len(CORE_FEATURES),
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Prediction Error: {str(e)}"
        )


# --- 7. Run Server ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
