"""GyanBot FastAPI application: multilingual ML intent classification + FAQ rejection."""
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
app = FastAPI(title="GyanBot | UIT Student Support", version="2.1.0")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)

def normalize(text: str) -> str:
    # Preserve Unicode combining marks: Gujarati/Hindi vowel signs are category M.
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = "".join(ch if unicodedata.category(ch)[0] in {"L", "M", "N"} or ch.isspace() or ch == "'" else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()

def detect_language(text: str) -> str:
    if re.search(r"[\u0A80-\u0AFF]", text): return "gu"
    if re.search(r"[\u0900-\u097F]", text): return "hi"
    return "en"

# Topic phrases route common paraphrases to the corresponding prepared FAQ.
# These rules select an approved response; they do not create institutional facts.
KEYWORDS = {
    "greeting": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "નમસ્તે", "નમસ્કાર", "नमस्ते", "नमस्कार"],
    "course_info": ["course", "courses", "programme", "program", "degree", "curriculum", "syllabus", "કોર્સ", "અભ્યાસક્રમ", "પ્રોગ્રામ", "कोर्स", "पाठ्यक्रम", "कार्यक्रम"],
    "timetable": ["timetable", "time table", "class schedule", "class timing", "lecture timing", "schedule", "સમયપત્રક", "ટાઇમ ટેબલ", "ક્લાસનો સમય", "समय सारणी", "टाइम टेबल", "कक्षा का समय"],
    "admission": ["admission", "apply", "application", "eligibility", "enrolment", "enrollment", "પ્રવેશ", "એડમિશન", "અરજી", "प्रवेश", "दाखिला", "आवेदन", "पात्रता"],
    "fees": ["fee", "fees", "tuition", "scholarship", "payment", "ફી", "શુલ્ક", "ફીસ", "સ્કોલરશિપ", "फीस", "शुल्क", "छात्रवृत्ति"],
    "exams": ["exam", "exams", "examination", "result", "hall ticket", "marksheet", "પરીક્ષા", "પરિણામ", "પ્રવેશપત્ર", "परीक्षा", "परिणाम", "प्रवेश पत्र"],
    "attendance": ["attendance", "absent", "present", "minimum attendance", "હાજરી", "ગેરહાજર", "ઉપસ્થિતિ", "उपस्थिति", "हाजिरी"],
    "assignments": ["assignment", "homework", "submission", "submit my work", "project submission", "સોંપણી", "અસાઇનમેન્ટ", "ગૃહકાર્ય", "असाइनमेंट", "गृहकार्य", "जमा करना"],
    "learning_support": ["study help", "learning support", "study material", "library", "mentor", "tutor", "અભ્યાસ સહાય", "અભ્યાસમાં મદદ", "લાઇબ્રેરી", "पढ़ाई में मदद", "अध्ययन सामग्री", "पढ़ाई में सहायता"],
    "contact_support": ["contact", "help desk", "support", "phone number", "email", "કૉન્ટેક્ટ", "સંપર્ક", "મદદ", "ફોન નંબર", "संपर्क", "मदद", "फोन नंबर", "ईमेल"]
}

def keyword_intent(text: str):
    hits = [(len(term), intent) for intent, terms in KEYWORDS.items() for term in terms if term in text]
    return max(hits)[1] if hits else None

FALLBACKS = {
    "en": "I’m not confident I understood that as a UIT student-support question. I can help with programmes, admissions, fees, timetables, exams, attendance, assignments and learning support. Please rephrase your question or contact UIT through the official university website. I won’t guess official fees, dates or policies.",
    "hi": "मुझे विश्वास नहीं है कि मैं इसे UIT छात्र-सहायता प्रश्न के रूप में समझ पाया हूँ। मैं प्रोग्राम, प्रवेश, फीस, टाइमटेबल, परीक्षा, उपस्थिति, असाइनमेंट और पढ़ाई में सहायता के बारे में मदद कर सकता हूँ। कृपया प्रश्न को दूसरे तरीके से पूछें या आधिकारिक वेबसाइट से UIT से संपर्क करें।",
    "gu": "હું આ પ્રશ્નને UIT વિદ્યાર્થી સહાયના પ્રશ્ન તરીકે સમજી શક્યો છું તેની ખાતરી નથી. હું પ્રોગ્રામ, પ્રવેશ, ફી, ટાઈમટેબલ, પરીક્ષા, હાજરી, અસાઇનમેન્ટ અને અભ્યાસ સહાય અંગે મદદ કરી શકું છું. કૃપા કરીને પ્રશ્ન ફરીથી પૂછો અથવા સત્તાવાર વેબસાઇટ દ્વારા UIT નો સંપર્ક કરો."
}

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
def health():
    return {"status":"ok", "project":"Project 01 - Intelligent Student Support Chatbot",
            "model":"Multilingual TF-IDF + Logistic Regression + FAQ similarity gate",
            "dataset_size":METRICS["dataset_size"], "intents":METRICS["intent_count"]}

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
        return {"reply":"Please enter a question.", "intent":"fallback", "confidence":0.0, "matched":False, "language":lang}

    # Explicit student-support topics are more reliable than a forced multiclass guess.
    intent = keyword_intent(text)
    if intent:
        answer = RESPONSES.get(intent, {}).get(lang) or RESPONSES.get(intent, {}).get("en", FALLBACKS[lang])
        return {"reply":answer, "intent":intent, "confidence":1.0, "matched":True, "language":lang, "method":"topic_match"}

    # Combine classifier probability with similarity to the labelled FAQ corpus.
    probs = MODEL.predict_proba([text])[0]
    idx = int(probs.argmax())
    predicted = str(MODEL.classes_[idx])
    model_confidence = float(probs[idx])
    query_vector = MODEL.named_steps["features"].transform([text])
    similarities = cosine_similarity(query_vector, TRAIN_VECTORS)[0]
    nearest = int(similarities.argmax())
    nearest_similarity = float(similarities[nearest])
    nearest_intent = TRAIN_INTENTS[nearest]

    # Probability alone is not sufficient: unrelated queries often get a high softmax score.
    if predicted == "out_of_scope" or nearest_intent == "out_of_scope":
        return {"reply":FALLBACKS[lang], "intent":"fallback", "confidence":round(nearest_similarity,3),
                "matched":False, "language":lang, "method":"out_of_scope"}

    # Reject weak matches. A lower threshold is retained for legitimate paraphrases,
    # but a model prediction must also have a reasonable margin/confidence.
    if nearest_similarity < 0.12 or (model_confidence < 0.30 and nearest_similarity < 0.20):
        return {"reply":FALLBACKS[lang], "intent":"fallback", "confidence":round(nearest_similarity,3),
                "matched":False, "language":lang, "method":"low_similarity"}

    if nearest_similarity >= 0.35 and (model_confidence < 0.48 or predicted != nearest_intent):
        intent = nearest_intent
        method = "faq_similarity"
    elif model_confidence >= 0.38:
        intent = predicted
        method = "ml_classifier"
    else:
        return {"reply":FALLBACKS[lang], "intent":"fallback", "confidence":round(model_confidence,3),
                "matched":False, "language":lang, "method":"low_confidence"}

    answer = RESPONSES.get(intent, {}).get(lang) or RESPONSES.get(intent, {}).get("en", FALLBACKS[lang])
    return {"reply":answer, "intent":intent, "confidence":round(max(model_confidence,nearest_similarity),3),
            "matched":True, "language":lang, "method":method}
