# The elucidation connector on its own, without the rest of nmrkit. Build it from the repository root.
FROM python:3.12-bookworm AS made
RUN python -m venv /venv && /venv/bin/pip install --no-cache-dir \
    "shiftpred @ git+https://github.com/steinbeck/shiftpred@66dcb4a9f595e3274f8a33672dc404dfc4ec213f" \
    "ailsa @ git+https://github.com/steinbeck/ailsa@2f5ee7a4d1356478eb8762a8f303d0f0be433533" \
    mcp==2.4.1 pydantic==2.14.4 numpy==2.6.0 scipy==1.18.1 nmrglue==0.12 rdkit==2026.9.3 jpype1==1.8.1 pystow boto3 uvicorn==0.58.0
# LSD, the structure generator (GPL version 2)
RUN curl -fsSL -o /lsd.tar.gz https://raw.githubusercontent.com/nuzillard/lsd/master/LSD-3.5.3.tar.gz \
    && echo "31cb9a11224f70487eae12f0e5fb062b081a939f38f4c21f35b1ef7ba3d26223  /lsd.tar.gz" | sha256sum -c \
    && mkdir /lsd && tar -xzf /lsd.tar.gz -C /lsd --strip-components=1 \
    && make -C /lsd/LsdSrc && make -C /lsd/OutlsdSrc && cp /lsd/LsdSrc/lsd /lsd/OutlsdSrc/outlsd /venv/bin/ && ln -s lsd /venv/bin/LSD
# CDK, and the program of nmrshiftdb2 that makes HOSE codes. nmrshiftdb2 replaces its file now and then: test, then change the sum
RUN mkdir /jars && cd /jars \
    && curl -fsSLO https://github.com/cdk/cdk/releases/download/cdk-2.8/cdk-2.8.jar \
    && curl -fsSL -o predictorc.jar https://sourceforge.net/projects/nmrshiftdb2/files/data/predictorc.jar/download \
    && printf '%s\n' "5dff6e365ecc21020e44aa31861b36a9cce34c51ed0b8713b8d25275552239b4  cdk-2.8.jar" \
       "e3c3365fb3ffdccd79bb1c39c457c2486e6170f88eeaca5f36c09587950a5090  predictorc.jar" | sha256sum -c \
    && chmod a+r *.jar

# nmr-cli, for raw spectra. Node comes from the same image, so that both fit
FROM node:24-bookworm-slim AS cli
WORKDIR /nmr-cli
COPY app/scripts/nmr-cli/package.json app/scripts/nmr-cli/package-lock.json ./
RUN PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci
COPY app/scripts/nmr-cli ./
RUN npm run build && npm prune --omit=dev && chmod a+rx build/index.js

FROM python:3.12-slim-bookworm
COPY --from=eclipse-temurin:17-jre /opt/java/openjdk /opt/java
COPY --from=made /venv /venv
COPY --from=made /jars /jars
COPY --from=cli /usr/local/bin/node /usr/local/bin/node
COPY --from=cli /nmr-cli /nmr-cli
RUN ln -s /nmr-cli/build/index.js /usr/local/bin/nmr-cli
RUN mkdir /samples && chown nobody /samples
WORKDIR /code
COPY app/__init__.py ./app/
COPY app/modules ./app/modules
USER nobody
ENV PATH=/venv/bin:/usr/local/bin:/usr/bin:/bin PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JAVA_HOME=/opt/java HOME=/tmp NMRKIT_HOSE_JARS=/jars
VOLUME /samples
ENTRYPOINT ["python", "-W", "ignore", "-m", "app.modules.elucidation.server", "--table", "/table/cumulative.sqlt", "--samples", "/samples", "--host", "0.0.0.0"]
