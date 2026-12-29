FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/local/share/nltk_data \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -m nltk.downloader -d "$NLTK_DATA" \
        punkt_tab averaged_perceptron_tagger_eng maxent_ne_chunker_tab words

COPY . .

# Fails the build if NLTK data is missing, then trains the model when absent.
RUN python -c "from ml.preprocess import extract_clause_signals; extract_clause_signals('The tenant shall pay Rs. 500.')" \
    && { [ -f ml/clause_risk_model.pkl ] || python ml/train.py; } \
    && useradd --create-home app \
    && mkdir -p data media/uploads static/charts staticfiles \
    && chown -R app:app data media static/charts staticfiles

USER app
EXPOSE 8000

# Long timeout: one audit can make several Gemini calls.
CMD ["sh", "-c", "python manage.py collectstatic --noinput && python manage.py migrate --noinput && exec gunicorn config.wsgi:application --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 2 --timeout 120"]
