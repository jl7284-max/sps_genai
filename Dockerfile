FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh

RUN sh /uv-installer.sh && rm /uv-installer.sh

ENV PATH="/root/.local/bin/:$PATH"

WORKDIR /code

COPY pyproject.toml uv.lock /code/

RUN uv sync --frozen --no-install-project

# Download the spaCy large English model
RUN /code/.venv/bin/python -m spacy download en_core_web_lg

COPY ./app /code/app
COPY ./helper_lib /code/helper_lib
COPY assignment2_cnn.pth /code/assignment2_cnn.pth

CMD ["/code/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]