# The dataset browser on its own, without the rest of nmrkit. Build it from the repository root.
FROM node:22 AS web
WORKDIR /web
COPY app/scripts/dataset-browser/package.json app/scripts/dataset-browser/package-lock.json ./
RUN npm ci
COPY app/scripts/dataset-browser ./
RUN npm run build

FROM python:3.11-slim
RUN pip install --no-cache-dir "fastapi<0.116" uvicorn pydantic boto3 "numpy<2" "rdkit>=2024.3"
WORKDIR /code
COPY app ./app
COPY --from=web /web/dist ./app/scripts/dataset-browser/dist
USER nobody
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "-m", "app.cli", "dataset", "browse"]
