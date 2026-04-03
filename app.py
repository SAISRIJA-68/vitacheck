from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "rf_model_v2.pkl")
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model          = bundle["model"]
label_encoders = bundle["label_encoders"]
target_encoder = bundle["target_encoder"]
feature_names  = bundle["feature_names"]
cat_cols       = bundle["cat_cols"]

RECOMMENDATIONS = {
    "Anemia": {
        "description": "Iron deficiency leading to reduced red blood cell production.",
        "deficient_in": "Iron, Vitamin B12, Folate",
        "foods": [
            {"name": "Spinach & Leafy Greens", "reason": "Rich in iron and folate",        "icon": "🥬"},
            {"name": "Red Meat & Liver",        "reason": "Heme iron & Vitamin B12",        "icon": "🥩"},
            {"name": "Lentils & Beans",         "reason": "Non-heme iron and folate",       "icon": "🫘"},
            {"name": "Fortified Cereals",       "reason": "Iron & B12 fortified",           "icon": "🥣"},
            {"name": "Eggs",                    "reason": "Good source of B12 and iron",    "icon": "🥚"},
            {"name": "Citrus Fruits",           "reason": "Vitamin C enhances iron uptake", "icon": "🍊"},
        ],
        "tip": "Pair iron-rich foods with Vitamin C. Avoid tea/coffee at mealtimes as they inhibit iron absorption.",
    },
    "Healthy": {
        "description": "No significant vitamin or mineral deficiency detected. Keep it up!",
        "deficient_in": "None",
        "foods": [
            {"name": "Colorful Vegetables", "reason": "Diverse micronutrients",        "icon": "🥗"},
            {"name": "Whole Grains",        "reason": "B vitamins, fiber, minerals",   "icon": "🌾"},
            {"name": "Lean Proteins",       "reason": "Amino acids & Vitamin B12",     "icon": "🍗"},
            {"name": "Fresh Fruits",        "reason": "Vitamins, antioxidants, fiber", "icon": "🍎"},
            {"name": "Nuts & Seeds",        "reason": "Vitamin E & minerals",          "icon": "🥜"},
            {"name": "Fatty Fish",          "reason": "Omega-3, Vitamin D, B12",       "icon": "🐟"},
        ],
        "tip": "Eat a rainbow of vegetables daily. Stay hydrated and keep up regular physical activity.",
    },
    "Night_Blindness": {
        "description": "Vitamin A deficiency affecting night and low-light vision.",
        "deficient_in": "Vitamin A",
        "foods": [
            {"name": "Carrots",           "reason": "Beta-carotene converts to Vit A", "icon": "🥕"},
            {"name": "Sweet Potatoes",    "reason": "Highest beta-carotene vegetable", "icon": "🍠"},
            {"name": "Liver",             "reason": "Richest preformed Vitamin A",     "icon": "🥩"},
            {"name": "Dark Leafy Greens", "reason": "High in beta-carotene",          "icon": "🥬"},
            {"name": "Mango & Papaya",    "reason": "Tropical Vitamin A sources",     "icon": "🥭"},
            {"name": "Dairy Products",    "reason": "Contain preformed Vitamin A",    "icon": "🥛"},
        ],
        "tip": "Lightly cook vegetables with a little fat to improve beta-carotene absorption.",
    },
    "Rickets_Osteomalacia": {
        "description": "Vitamin D & calcium deficiency causing weak, soft bones.",
        "deficient_in": "Vitamin D, Calcium",
        "foods": [
            {"name": "Fatty Fish (Salmon)", "reason": "Highest natural Vitamin D",     "icon": "🐟"},
            {"name": "Fortified Milk",      "reason": "Calcium & Vitamin D fortified", "icon": "🥛"},
            {"name": "Egg Yolks",           "reason": "Natural source of Vitamin D",   "icon": "🥚"},
            {"name": "UV Mushrooms",        "reason": "Plant-based Vitamin D",         "icon": "🍄"},
            {"name": "Cheese & Yogurt",     "reason": "Rich in calcium",               "icon": "🧀"},
            {"name": "Almonds",             "reason": "Good calcium content",          "icon": "🌰"},
        ],
        "tip": "Get 15-30 minutes of sunlight daily. Vitamin D and calcium work together.",
    },
    "Scurvy": {
        "description": "Severe Vitamin C deficiency causing connective tissue breakdown.",
        "deficient_in": "Vitamin C",
        "foods": [
            {"name": "Oranges & Lemons", "reason": "Classic Vitamin C sources",          "icon": "🍋"},
            {"name": "Bell Peppers",     "reason": "More Vitamin C than oranges",         "icon": "🫑"},
            {"name": "Strawberries",     "reason": "Excellent Vitamin C",                "icon": "🍓"},
            {"name": "Broccoli",         "reason": "Vitamin C & antioxidants",           "icon": "🥦"},
            {"name": "Guava",            "reason": "One of the richest Vitamin C fruits", "icon": "🍈"},
            {"name": "Tomatoes",         "reason": "Good everyday Vitamin C source",     "icon": "🍅"},
        ],
        "tip": "Vitamin C is heat-sensitive. Eat fruits raw and lightly steam vegetables to preserve content.",
    },
}


def encode_input(data):
    row = []
    for feat in feature_names:
        val = data.get(feat, 0)
        if feat in cat_cols:
            le = label_encoders[feat]
            val = le.transform([str(val)])[0] if str(val) in le.classes_ else 0
        row.append(float(val))
    return np.array(row).reshape(1, -1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        X = encode_input(data)
        pred_idx   = model.predict(X)[0]
        pred_proba = model.predict_proba(X)[0]
        diagnosis  = target_encoder.inverse_transform([pred_idx])[0]
        confidence = float(pred_proba[pred_idx]) * 100
        class_probs = {
            target_encoder.inverse_transform([i])[0]: round(float(p) * 100, 1)
            for i, p in enumerate(pred_proba)
        }
        rec = RECOMMENDATIONS.get(diagnosis, RECOMMENDATIONS["Healthy"])
        return jsonify({
            "diagnosis":      diagnosis,
            "confidence":     round(confidence, 1),
            "class_probs":    class_probs,
            "recommendation": rec,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  ✅  VitaCheck is running!")
    print("  👉  Open your browser and go to:")
    print("      http://127.0.0.1:5000")
    print("="*55 + "\n")
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
