FROM continuumio/miniconda3:25.3.1-1 AS nmrkit-ms
ARG TARGETARCH=amd64

ENV PYTHON_VERSION=3.10
ENV OPENBABEL_VERSION=v3.1

ARG RELEASE_VERSION
ENV RELEASE_VERSION=${RELEASE_VERSION}

# Install runtime and build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    software-properties-common \
    openjdk-17-jre \
    poppler-utils \
    curl \
    build-essential \
    gcc \
    g++ \
    git \
    wget && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    conda update -n base -c defaults conda

RUN apt-get update && apt-get -y install docker.io

RUN conda config --remove-key channels && \
    conda config --add channels conda-forge && \
    conda config --set channel_priority strict

RUN conda install -y \
    "python=${PYTHON_VERSION}" \
    "openbabel>=${OPENBABEL_VERSION}"

RUN pip3 install rdkit

RUN python3 -m pip install -U pip

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-${TARGETARCH}/

RUN git clone "https://github.com/rinikerlab/lightweight-registration.git" lwreg
RUN chmod +x lwreg
RUN pip3 install --editable ./lwreg/.

WORKDIR /code
COPY ./requirements.txt /code/requirements.txt
COPY ./alembic.ini /code/alembic.ini

RUN pip3 install --upgrade setuptools pip

RUN pip3 install --no-cache-dir -r /code/requirements.txt

RUN python3 -m pip uninstall -y uvicorn

RUN python3 -m pip install uvicorn[standard]

COPY ./app /code/app

# Download the setup script first so a failure fails the build instead of being masked by the pipe
RUN curl -fsSL https://deb.nodesource.com/setup_24.x -o /tmp/nodesource_setup.sh && \
    bash /tmp/nodesource_setup.sh && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/* /tmp/nodesource_setup.sh
RUN npm install -g npm@latest

RUN npm install -g /code/app/scripts/nmr-cli

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80", "--workers", "4", "--reload"]