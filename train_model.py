"""Train and evaluate GyanBot's multilingual Project 01 intent classifier."""
from pathlib import Path
import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "faq_intents.csv"

def normalize(text):
    return " ".join(str(text).lower().strip().split())

def main():
    data = pd.read_csv(DATA).dropna(subset=["text", "intent"])
    data["text"] = data["text"].map(normalize)
    data = data.drop_duplicates(subset=["text", "intent"])
    X_train, X_test, y_train, y_test = train_test_split(
        data.text, data.intent, test_size=0.25, random_state=42, stratify=data.intent)
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1,2), strip_accents="unicode", sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2,5), min_df=1,
                                 strip_accents="unicode", sublinear_tf=True))
    ])
    model = Pipeline([("features", features), ("classifier", LogisticRegression(
        max_iter=2500, class_weight="balanced", C=2.0, random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    out = ROOT / "models"; out.mkdir(exist_ok=True)
    joblib.dump(model, out / "intent_classifier.joblib")
    metrics = {"accuracy": float(accuracy_score(y_test,pred)), "train_size":len(y_train),
        "test_size":len(y_test), "dataset_size":len(data), "intent_count":int(data.intent.nunique()),
        "language_note":"English, Hindi and Gujarati examples; language identification is heuristic",
        "classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0),
        "confusion_matrix":confusion_matrix(y_test,pred,labels=model.classes_).tolist(),
        "labels":model.classes_.tolist()}
    (out / "evaluation.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("classification_report","confusion_matrix")},indent=2))
if __name__ == "__main__": main()
