FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/

# Train and register the model as part of the image build. This makes the
# image fully self-contained and reproducible from source + data alone —
# no need to commit binary model artifacts (mlruns/, models/*.json) to
# git. Anyone who clones the repo and builds this image gets a working
# API without any manual local training step first.
RUN python src/train.py

EXPOSE 8000

# Shell form (not exec form) so $PORT gets expanded — Render injects its
# own PORT env var at runtime; defaults to 8000 for local `docker run`.
CMD uvicorn src.serve:app --host 0.0.0.0 --port ${PORT:-8000}