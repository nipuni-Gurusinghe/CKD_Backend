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
# This allows your React web app and Flutter app to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. Configuration & Constants ---
CORE_FEATURES = ['age', 'gender', 'cr', 'ua', 'ca', 'na', 'k', 'cl', 'al', 'pr']
rate_mapping = {'L': 0, 'M': 1, 'H': 2, 'N': -1}
reverse_rate_mapping = {0: 'L', 1: 'M', 2: 'H'}

# --- 3. Load Your Models ---
# Make sure these .pkl files are in the same folder as main.py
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
    """
    extracted_values = {}
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = ""
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"
        
        # Regex for Age and Gender
        age_match = re.search(r'(Age|Age/Sex):\s*(\d+)', text, re.IGNORECASE)
        gender_match = re.search(r'(Gender|Sex):\s*(Female|Male|F|M)|Age/Sex:.?/\s(F|M)', text, re.IGNORECASE)
        
        if age_match:
            extracted_values['age'] = float(age_match.group(2))
        if gender_match:
            # Get the last non-empty group (handles different regex formats)
            g_val = [g for g in gender_match.groups() if g is not None][-1]
            extracted_values['gender'] = g_val[0].upper() # Result: 'M' or 'F'
        
        # Mapping for blood/urine results
        result_mapping = {
            'Creatinine': 'cr', 'Uric Acid': 'ua', 'Calcium': 'ca',
            'Sodium': 'na', 'Potassium': 'k', 'Chloride': 'cl',
            'Albumin': 'al', 'Total Protein': 'pr',
        }
        
        for report_name, model_var in result_mapping.items():
            # Looks for "Name: 1.23" or "Name 1.23"
            match = re.search(r'{}.*?(\d+\.?\d+)'.format(re.escape(report_name)), text, re.IGNORECASE)
            if match:
                extracted_values[model_var] = float(match.group(1))
        
        # Fill missing features with NaN so the Model Pipeline's Imputer can work
        for feature in CORE_FEATURES:
            if feature not in extracted_values:
                extracted_values[feature] = np.nan
                
        return extracted_values

    except Exception as e:
        print(f"Parsing error: {e}")
        return None

# --- 5. API Endpoints ---

@app.get("/")
def read_root():
    return {"message": "CKD Prediction API is running. Go to /docs for Swagger UI."}

@app.post("/predict")
async def predict_ckd(file: UploadFile = File(...)):
    """
    Accepts a PDF file, parses it, and returns CKD Diagnosis and Severity.
    """
    # Verify file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # 1. Read file bytes
    pdf_bytes = await file.read()
    
    # 2. Extract Data
    data_dict = parse_pdf_to_dict(pdf_bytes)
    
    if data_dict is None:
        raise HTTPException(status_code=500, detail="Failed to parse PDF content.")

    # 3. Prepare Data for Model
    # Important: Dataframe must have columns in the exact order as training
    input_df = pd.DataFrame([data_dict], columns=CORE_FEATURES)
    
    try:
        # 4. Tier 1 Prediction (Diagnosis)
        diag_pred = int(diag_model.predict(input_df)[0])
        diagnosis_status = "Yes CKD" if diag_pred == 1 else "No CKD"
        
        # 5. Tier 2 Prediction (Severity)
        severity_rate = "N/A"
        if diag_pred == 1:
            sev_pred = int(sev_model.predict(input_df)[0])
            severity_rate = reverse_rate_mapping.get(sev_pred, "Unknown")

        # 6. Return Response
        return {
            "prediction": {
                "has_ckd": bool(diag_pred),
                "diagnosis_label": diagnosis_status,
                "severity_label": severity_rate
            },
            "extracted_data": {k: (None if pd.isna(v) else v) for k, v in data_dict.items()}
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

# --- 6. Run Server ---
if __name__ == "__main__":
    # Use 0.0.0.0 to allow external connections (like from your Phone)
    uvicorn.run(app, host="0.0.0.0", port=8000)