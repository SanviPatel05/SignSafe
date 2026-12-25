# SignSafe

A Django app that screens internship offers, employment contracts, NDAs and rental/PG agreements for clauses worth questioning before you sign.

## Problem

Students and early-career hires often sign agreements containing service bonds, forfeitable deposits, one-sided termination or broad IP assignment without noticing. SignSafe splits a document into clauses, labels each one `Safe`, `Caution` or `Red Flag`, explains the flagged ones in plain English and drafts an email asking for changes.

It is a first-pass screen and a portfolio project. It is not legal advice, and its classifier is not reliable enough to clear a document.

## Screenshots

![Upload workspace](docs/home.png)
![Audit report and negotiation draft](docs/report.png)

## Architecture

```mermaid
flowchart TD
    U[Upload: PDF, image or text] --> T{File type}
    T -->|PDF| P[pdfplumber]
    T -->|JPG / PNG| C[OpenCV: grayscale, denoise, threshold]
    T -->|TXT| R[Direct read]
    C --> O[Gemini transcription]
    P --> N
    O --> N
    R --> N
    N[NLTK: sentence split, tokens, POS, NER, chunking] --> M[TF-IDF + Logistic Regression]
    M --> A[Auditor agent: score, explanations, rewrites]
    A --> G[Negotiator agent: email draft]
    G --> D[Django report + Matplotlib chart]
```

The classifier sees only the clause text. The NLTK amounts, durations, entities and obligation phrases are shown in the report but are not model features.

Both agents fall back to rule-based templates if the Gemini key is missing or a request fails. Image uploads are the exception: reading them requires Gemini.

**Safety score:** `100 * 0.85^(red flags) * 0.95^(cautions)`, rounded. It compounds per flag, so a long document cannot dilute a serious clause.

## Tech stack

| Layer | Tools |
|---|---|
| Web | Django 6.1.4, vanilla JS, hand-written CSS, WhiteNoise |
| Extraction | pdfplumber, OpenCV (headless) |
| NLP and ML | NLTK, scikit-learn, pandas, Joblib |
| LLM | Gemini through `google-genai` (default `gemini-2.5-flash`) |
| Charts | Matplotlib |
| Storage | SQLite |
| Packaging | Docker, Docker Compose, Gunicorn |

## Evaluation

The dataset is `data/clauses.csv`: 150 synthetic, AI-drafted clauses, 50 per label. The labels have not been reviewed by a lawyer. The split is 80/20 stratified, so the test set has only 30 clauses. Read the 5-fold figure alongside it.

Output of `python ml/train.py`:

```text
Accuracy: 0.400

              precision    recall  f1-score   support

        Safe       0.31      0.40      0.35        10
     Caution       0.50      0.20      0.29        10
    Red Flag       0.46      0.60      0.52        10

    accuracy                           0.40        30
   macro avg       0.42      0.40      0.39        30
weighted avg       0.42      0.40      0.39        30

                 Safe  Caution  Red Flag
actual Safe         4        2         4
actual Caution      5        2         3
actual Red Flag     4        0         6

5-fold accuracy: 0.440 +/- 0.071
Model saved to C:\Users\a\OneDrive\Desktop\SignSafe\ml\clause_risk_model.pkl
```

## Setup

### Local (Python 3.12, Windows PowerShell)

```powershell
git clone https://signsafe-5oem.onrender.com/ signsafe
**Live Demo:** https://signsafe-5oem.onrender.com *(hosted on Render free tier; first load may take ~60s to wake up)*
cd signsafe
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python ml/train.py
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000. NLTK data downloads on the first audit.

A `.env` file is optional for local runs:

```ini
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

### Docker

Compose requires a `.env` file containing a `SECRET_KEY`, because it runs with `DEBUG=False`.

```ini
SECRET_KEY=replace_with_a_long_random_string
GEMINI_API_KEY=your_key
```

Generate a key with `python -c "import secrets; print(secrets.token_urlsafe(50))"`, then:

```bash
docker compose up --build
```

The app is served on http://127.0.0.1:8000. The image includes the NLTK data and trains the model during the build. The database and uploads persist in named volumes.

## API

`POST /api/audit/` audits raw text without saving a report.

In Postman:

1. Set the method to `POST` and the URL to `http://127.0.0.1:8000/api/audit/`.
2. Under Body, choose `raw`, then `JSON`.
3. Send:

```json
{
  "doc_type": "Offer Letter",
  "text": "1. You shall serve a 2 year bond or pay Rs. 1,50,000 as penalty.\n2. Either party may terminate with 30 days written notice."
}
```

The response contains `doc_type`, `summary`, `safety_score`, `counts`, `flagged_clauses`, `clauses` (label, confidence, probabilities and signals) and `email`.

| Status | Meaning |
|---|---|
| 200 | Audit completed |
| 400 | Invalid JSON, missing `text`, or text empty or over 30,000 characters |
| 405 | Method other than POST |
| 422 | No clauses found in the text |

## Limitations

- **Classifier accuracy is low.** The first baseline on this dataset was about 44% in 5-fold cross-validation, against 33% for random guessing. It has marked a 2-year service bond as safe and a routine rent receipt clause as a red flag.
- **Small, synthetic data.** It does not reflect the length or drafting style of real contracts.
- **Negation is weak.** The `english` stop word list drops words such as "no" and "not", which can reverse a clause's meaning.
- **One clause at a time.** Cross-references, definitions and clauses that are absent are not detected.
- **English only**, and scanned PDFs without a text layer are rejected.
- **LLM output can be wrong.** Check explanations and rewrites before relying on them.
- **Privacy.** With a Gemini key set, document text and images are sent to Google.
- **No authentication or rate limiting.** Anyone with access can view or delete reports and consume API quota. Do not expose it publicly as is.
- **Demo-grade file serving.** Django serves uploads and charts itself when `DEBUG=False`.

## Future work

1. Add keyword rules for high-severity patterns (bonds, forfeiture, termination without notice) on top of the model.
2. Grow the dataset with reviewed, anonymised clauses, then compare stop word settings and linear SVM or embedding-based models. Track Red Flag recall first.
3. Add user accounts, per-user report access and rate limits.
4. Run audits in a background worker and move uploads to object storage.
5. Add OCR for scanned PDFs and support for Indian languages.
6. Add automated tests and CI.