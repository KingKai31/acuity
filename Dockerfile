FROM python:3.11-slim-bookworm

ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 acuity

COPY acuity ./acuity
COPY assets ./assets

USER acuity
CMD ["python","-m","acuity","selftest"]
