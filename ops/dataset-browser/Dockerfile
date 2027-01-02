# The dataset browser on its own, without the rest of nmrkit. Build it from the repository root.
FROM node:22 AS web
WORKDIR /web
COPY app/scripts/dataset-browser/package.json app/scripts/dataset-browser/package-lock.json ./
RUN npm ci
COPY app/scripts/dataset-browser ./
RUN npm run build

# nmr-cli, which picks the peaks of uploaded spectra
FROM node:24-bookworm-slim AS cli
WORKDIR /nmr-cli
COPY app/scripts/nmr-cli/package.json app/scripts/nmr-cli/package-lock.json ./
RUN PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci
COPY app/scripts/nmr-cli ./
RUN npm run build && npm prune --omit=dev && chmod a+rx build/index.js

FROM python:3.11-slim
RUN pip install --no-cache-dir "fastapi<0.116" uvicorn pydantic boto3 "numpy<2" "rdkit>=2024.3" jpype1==1.5.2 "pystow>=0.4.9" cryptography
# CSP5, the neural network of the prediction page; the usual torch would bring 5 GB for graphics cards
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url $TORCH_INDEX && pip install --no-cache-dir csp5==0.3.3 "numpy<2"
# Predictions need Java, and keep what they download in /cache
COPY --from=eclipse-temurin:17-jre /opt/java/openjdk /opt/java
COPY --from=cli /usr/local/bin/node /usr/local/bin/node
COPY --from=cli /nmr-cli /nmr-cli
RUN ln -s /nmr-cli/build/index.js /usr/local/bin/nmr-cli
RUN mkdir /cache /uploads && chown nobody /cache /uploads
WORKDIR /code
COPY app ./app
COPY --from=web /web/dist ./app/scripts/dataset-browser/dist
USER nobody
# The history of a sample names the version that wrote it, and there is no git in here to ask
ARG NMRKIT_COMMIT=unknown
ENV NMRKIT_COMMIT=$NMRKIT_COMMIT
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JAVA_HOME=/opt/java NMRKIT_CACHE=/cache/nmrkit PYSTOW_HOME=/cache/pystow
VOLUME /cache /uploads
ENTRYPOINT ["python", "-m", "app.cli", "dataset", "browse"]
