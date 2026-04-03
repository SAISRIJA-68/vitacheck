# VitaCheck – Vitamin Deficiency Predictor (Flask App)

## ⚡ Quick Start (3 steps)

### Step 1 — Install dependencies
Open a terminal in this folder and run:
```
pip install -r requirements.txt
```

### Step 2 — Start the server
```
python app.py
```

You should see:
```
===================================================
  ✅  VitaCheck is running!
  👉  Open your browser and go to:
      http://127.0.0.1:5000
===================================================
```

### Step 3 — Open in browser
Go to **http://127.0.0.1:5000** in Chrome, Firefox, or Edge.

---

## ❗ Common Fix — "Failed to Fetch" Error

This error means the Flask server is **not running**.

**Fix:**
1. Open a terminal (Command Prompt / PowerShell on Windows, Terminal on Mac/Linux)
2. Navigate to this folder:  `cd path/to/vitacheck_app`
3. Run:  `python app.py`
4. Keep that terminal open
5. Refresh your browser at http://127.0.0.1:5000

---

## Files

| File | Description |
|---|---|
| `app.py` | Flask web server + prediction logic |
| `rf_model_v2.pkl` | Trained Random Forest model (96.75% accuracy) |
| `templates/index.html` | Web interface |
| `requirements.txt` | Python dependencies |

## Model Details

- **Algorithm**: Random Forest Classifier
- **Test Accuracy**: 96.75%
- **Dataset**: 4,000 samples, 31 features
- **Classes**: Healthy · Anemia · Rickets/Osteomalacia · Night Blindness · Scurvy

## Disclaimer

For educational and informational purposes only.  
Not a substitute for professional medical advice or diagnosis.
