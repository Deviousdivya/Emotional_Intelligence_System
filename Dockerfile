FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8001
WORKDIR /app

# The app uses only the standard library, so there is nothing to pip install.
COPY emotion_model.py ratelimit.py app.py train_data.csv ./
COPY public ./public

RUN useradd --create-home appuser
USER appuser

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health')"
CMD ["python", "app.py"]
