FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh

RUN sh /uv-installer.sh && rm /uv-installer.sh

ENV PATH="/root/.local/bin:$PATH"
ENV UV_PYTHON=3.13
ENV UV_PYTHON_DOWNLOADS=never

WORKDIR /code

COPY pyproject.toml uv.lock /code/

RUN uv sync --frozen --no-install-project

# Install spaCy English model
RUN /code/.venv/bin/python -m spacy download en_core_web_lg

COPY ./app /code/app
COPY ./helper_lib /code/helper_lib

COPY assignment2_cnn.pth /code/assignment2_cnn.pth
COPY rnn_text_model.pth /code/rnn_text_model.pth
COPY assignment3_gan.pth /code/assignment3_gan.pth
COPY assignment4_energy.pth /code/assignment4_energy.pth
COPY assignment4_diffusion.pth /code/assignment4_diffusion.pth

CMD ["/code/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]