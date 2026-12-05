# GyanBot — UIT Student Support Chatbot (Project 01)

Multilingual (English/Hindi/Gujarati) supervised ML chatbot for Unitedworld Institute of Technology, Karnavati University. It is built around the Project 01 requirements: FAQ dataset, NLP preprocessing, intent labels, scikit-learn classifier, prepared responses, fallback, interface, testing and report.

## Features
- TF-IDF word and character n-gram features + Logistic Regression.
- 402 curated labelled examples across 11 classes (10 student-support intents + out-of-scope).
- English, Hindi and Gujarati sample utterances and prepared replies.
- Functional sidebar: Chat, Programmes, Admissions, FAQs, ML Model Lab, Contact & Help.
- Confidence/nearest-example handling and safe fallback for unrelated or uncertain questions.
- UIT programme, admissions and contact links point to official Karnavati University pages. The bot does not invent fees, timetables, deadlines, attendance rules or exam dates.
- FastAPI backend with `/api/chat`, `/api/health` and `/api/metrics`.

## Run locally (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000.

## Retrain the model
```powershell
python train_model.py
```
This performs a stratified 75/25 split (`random_state=42`), trains the TF-IDF + Logistic Regression pipeline, saves `models/intent_classifier.joblib`, and writes `models/evaluation.json`.

## Run tests
```powershell
pip install pytest httpx
pytest -q
```

## Deploy to Vercel Hobby
Vercel's current FastAPI integration detects the root-level `app.py` FastAPI `app` automatically; no custom rewrite or Gemini API key is needed for this ML version.

1. Create a GitHub repository and upload the **contents** of this project folder.
2. In Vercel, select **Add New → Project** and import the repository.
3. Keep the project root at the folder containing `app.py`, `index.html`, `requirements.txt` and `vercel.json`.
4. Leave the build settings on automatic detection. Do not add a Gemini key; this version runs locally from the trained scikit-learn model.
5. Deploy on the Hobby plan and test `/`, `/api/health`, `/api/metrics` and a chat question.

If Vercel prompts for Pro, do not upgrade immediately. Check the exact prompt and project settings; this project does not require Pro-specific features by design. Actual Hobby usage limits still apply.

## Project files
- `app.py` — FastAPI routes and inference logic.
- `index.html` — complete frontend and functional sidebar.
- `data/faq_intents.csv` — labelled training data.
- `data/responses.json` — prepared multilingual responses.
- `train_model.py` — reproducible model training and evaluation.
- `models/intent_classifier.joblib` — trained model.
- `models/evaluation.json` — evaluation results.
- `notebooks/Project_01_Annotated.ipynb` — academic notebook.
- `tests/test_chatbot.py` — automated tests.
- `PROJECT_REPORT.md` — project report.

## Academic note
The held-out accuracy in the included evaluation is a baseline on a small curated dataset, not a guarantee of real-world performance. See `PROJECT_REPORT.md` for methodology, results, limitations and future scope.
