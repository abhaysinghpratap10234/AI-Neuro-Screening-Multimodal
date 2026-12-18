# NeuroScreen AI — Multimodal Screening System (v2)

## 1. Overview
A complete local healthcare-style Flask dashboard uniting **all four datasets and model suites** of the capstone project:
1. **SFARI Resting-State EEG (`OpenNeuro ds006780`):** 103 BDF recordings (`40` TD, `63` ASD) with 49 statistical, Hjorth, and spectral features + saved Random Forest and Logistic Regression models.
2. **AutismBD Webcam Eye-Tracking:** 72 participant sessions (`36` TD, `36` ASD) with gaze scatter plots, head pose (`yaw`, `pitch`, `roll`), Eye Aspect Ratio (EAR), 61 extracted features, and Random Forest (`0.916` repeated CV ROC-AUC).
3. **Mendeley Paired EEG + M-CHAT:** 28 participants (`15` ASD, `13` Control) combining 8-channel EEG statistics (`32` features) and 23-item M-CHAT answers (`55` total features).
4. **Interactive Autism Risk Quiz (`/risk-screening`):**
   - **23-Question M-CHAT Risk Screening:** User-friendly Yes/No checklist from `Mchat Questions.pdf`, computing Low / Moderate / Elevated screening risk with item-by-item flags, experimental ML reference, and local CSV storage.
   - **AQ-10 Child Behavioral ML Predictor:** Trained on 292 child records (`Autism-Child-Data.arff`, `0.996` F1).

> **Research Disclaimer:** Strictly an academic research prototype. Does not provide medical diagnoses.

---

## 2. How to Run in VS Code (Windows PowerShell)

1. Open folder `C:\projects\CAPSTONE\AI_Neuro_Screening_Multimodal` in VS Code.
2. Open Terminal (`Ctrl + ~`).
3. Install dependencies if needed:
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. Start the web server:
   ```powershell
   python app.py
   ```
5. Open **`http://127.0.0.1:5000`** in your browser.
