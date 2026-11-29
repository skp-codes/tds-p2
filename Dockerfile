# Playwright's image already has Chromium and its system libraries.
FROM mcr.microsoft.com/playwright/python:v1.49.0-noble
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && playwright install chromium
COPY app ./app
# Hugging Face Spaces expects port 7860.
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
