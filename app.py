"""GyanBot FastAPI application: multilingual ML intent classification + approved FAQ responses."""
from pathlib import Path
import json, re, unicodedata
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODEL = joblib.load(BASE / "models" / "intent_classifier.joblib")
RESPONSES = json.loads((BASE / "data" / "responses.json").read_text(encoding="utf-8"))
METRICS = json.loads((BASE / "models" / "evaluation.json").read_text(encoding="utf-8"))
TRAIN_DATA = pd.read_csv(BASE / "data" / "faq_intents.csv").fillna("")
TRAIN_TEXTS = TRAIN_DATA["text"].astype(str).tolist()
TRAIN_INTENTS = TRAIN_DATA["intent"].astype(str).tolist()
TRAIN_VECTORS = MODEL.named_steps["features"].transform(TRAIN_TEXTS)
app = FastAPI(title="GyanBot | UIT Student Support", version="2.0.0")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    return re.sub(r"\s+", " ", text)

def detect_language(text: str) -> str:
    if re.search(r"[\u0A80-\u0AFF]", text): return "gu"
    if re.search(r"[\u0900-\u097F]", text): return "hi"
    return "en"

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    return {"status":"ok", "project":"Project 01 - Intelligent Student Support Chatbot",
            "model":"Multilingual TF-IDF + Logistic Regression", "dataset_size":METRICS["dataset_size"],
            "intents":METRICS["intent_count"]}

@app.get("/api/metrics")
def metrics():
    return {"accuracy":METRICS["accuracy"], "train_size":METRICS["train_size"],
            "test_size":METRICS["test_size"], "dataset_size":METRICS["dataset_size"],
            "intent_count":METRICS["intent_count"], "labels":METRICS["labels"]}

@app.post("/api/chat")
def chat(payload: ChatRequest):
    text = normalize(payload.message)
    lang = detect_language(text)
    if not text:
        return {"reply":"Please enter a question.","intent":"fallback","confidence":0.0,"matched":False,"language":lang}
    probs = MODEL.predict_proba([text])[0]
    idx = int(probs.argmax()); intent = str(MODEL.classes_[idx]); confidence = float(probs[idx])
    # Exact/near-exact multilingual examples can be under-confident in a small corpus.
    query_vector = MODEL.named_steps["features"].transform([text])
    similarities = cosine_similarity(query_vector, TRAIN_VECTORS)[0]
    nearest = int(similarities.argmax()); nearest_similarity = float(similarities[nearest])
    if nearest_similarity >= 0.90:
        intent = TRAIN_INTENTS[nearest]
        confidence = max(confidence, nearest_similarity)
    # Low-confidence and out-of-domain questions receive a safe fallback.
    if intent == "out_of_scope" or confidence < 0.30:
        fallback = {
          "en":"I'm not confident enough to classify that question. Try asking about programmes, admissions, fees, timetable, exams, attendance, assignments or learning support. For official answers, contact UIT through the university website.",
          "hi":"मैं इस प्रश्न को पर्याप्त विश्वास के साथ वर्गीकृत नहीं कर पा रहा हूँ। प्रोग्राम, प्रवेश, फीस, टाइमटेबल, परीक्षा, उपस्थिति, असाइनमेंट या पढ़ाई में सहायता के बारे में पूछें। आधिकारिक उत्तर के लिए विश्वविद्यालय की वेबसाइट से UIT से संपर्क करें।",
          "gu":"હું આ પ્રશ્નનું પૂરતા વિશ્વાસ સાથે વર્ગીકરણ કરી શકતો નથી. પ્રોગ્રામ, પ્રવેશ, ફી, ટાઈમટેબલ, પરીક્ષા, હાજરી, અસાઇનમેન્ટ અથવા અભ્યાસ સહાય વિશે પૂછો. સત્તાવાર જવાબ માટે યુનિવર્સિટી વેબસાઇટ દ્વારા UIT નો સંપર્ક કરો."}
        return {"reply":fallback[lang],"intent":"fallback","confidence":round(confidence,3),"matched":False,"language":lang}
    answer = RESPONSES.get(intent, {}).get(lang) or RESPONSES.get(intent, {}).get("en", "Please contact UIT support for an official answer.")
    return {"reply":answer,"intent":intent,"confidence":round(confidence,3),"matched":True,"language":lang}
