# `dataset daily` with everything its steps need. Build it from the repository root.
FROM node:24-bookworm-slim AS cli
WORKDIR /nmr-cli
COPY app/scripts/nmr-cli/package.json app/scripts/nmr-cli/package-lock.json ./
RUN PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci
COPY app/scripts/nmr-cli ./
RUN npm run build && npm prune --omit=dev && chmod a+rx build/index.js

FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir boto3 "numpy<2" "rdkit>=2024.3" py2opsin
# The pictures in the bags need Chromium. The version must be that of playwright in nmr-cli's package.json.
COPY --from=mcr.microsoft.com/playwright:v1.63.0-noble /ms-playwright /ms-playwright
COPY --from=cli /usr/local/bin/node /usr/local/bin/node
COPY --from=cli /nmr-cli /nmr-cli
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils && node /nmr-cli/node_modules/playwright/cli.js install-deps chromium \
    && rm -rf /var/lib/apt/lists/* && ln -s /nmr-cli/build/index.js /usr/local/bin/nmr-cli
# OPSIN, which turns the names in papers into structures, needs Java
COPY --from=eclipse-temurin:17-jre /opt/java/openjdk /opt/java
RUN mkdir /work && chown nobody /work
WORKDIR /code
COPY app ./app
USER nobody
ARG NMRKIT_COMMIT=unknown
ENV NMRKIT_COMMIT=$NMRKIT_COMMIT PATH=/opt/java/bin:$PATH HOME=/work PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BASE_NMRIUM_URL=http://127.0.0.1:3000/ SNAPSHOT_BROWSER=chromium
VOLUME /work
# The first process serves the page that draws the spectra
ENTRYPOINT ["sh", "-c", "python -m http.server 3000 --bind 127.0.0.1 --directory /nmrium >/dev/null 2>&1 & exec python -m app.cli dataset daily --root /work --bucket \"$BUCKET\" \"$@\"", "daily"]
