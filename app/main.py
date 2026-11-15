from io import BytesIO

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from PIL import Image

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel
from app.image_classifier import ImageClassifier
from app.rnn_model import LSTMModel, generate_text_rnn

from fastapi.responses import StreamingResponse
from app.gan_generator import Assignment3ImageGenerator

from app.diffusion_generator import DiffusionImageGenerator
from app.energy_generator import EnergyImageGenerator

# =========================================================
# FastAPI App
# =========================================================

app = FastAPI()


# =========================================================
# Existing Bigram Text Generator
# =========================================================

corpus = """
this is a simple test corpus for text generation.
this corpus is used by the bigram model.
"""

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


# =========================================================
# Word Embedding Model
# =========================================================

embedding_model = EmbeddingModel()


class EmbeddingRequest(BaseModel):
    word: str


# =========================================================
# CNN Image Classifier
# =========================================================

classifier = ImageClassifier(
    model_path="assignment2_cnn.pth"
)


# =========================================================
# RNN / LSTM Text Generation Model
# =========================================================

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

checkpoint = torch.load(
    "rnn_text_model.pth",
    map_location=device
)

rnn_stoi = checkpoint["stoi"]
rnn_itos = checkpoint["itos"]
rnn_vocab_size = checkpoint["vocab_size"]

rnn_model = LSTMModel(
    vocab_size=rnn_vocab_size
).to(device)

rnn_model.load_state_dict(
    checkpoint["model_state_dict"]
)

rnn_model.eval()

assignment3_generator = Assignment3ImageGenerator(
    model_path="assignment3_gan.pth",
    device=device
)

diffusion_generator = DiffusionImageGenerator(
    model_path="assignment4_diffusion.pth",
    device=device
)

energy_generator = EnergyImageGenerator(
    model_path="assignment4_energy.pth",
    device=device
)

# =========================================================
# Root Endpoint
# =========================================================

@app.get("/")
def read_root():
    return {
        "Hello": "World"
    }


# =========================================================
# Original Bigram Endpoint
# =========================================================

@app.post("/generate")
def generate_text(
    request: TextGenerationRequest
):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )

    return {
        "generated_text": generated_text
    }


# =========================================================
# Embedding Endpoint
# =========================================================

@app.post("/embedding")
def get_embedding(
    request: EmbeddingRequest
):
    vector = embedding_model.get_embedding(
        request.word
    )

    return {
        "word": request.word,
        "dimension": len(vector),
        "vector": vector
    }


# =========================================================
# CNN Classification Endpoint
# =========================================================

@app.post("/classify")
async def classify_image(
    file: UploadFile = File(...)
):
    image_bytes = await file.read()

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    predicted_class_id, predicted_class = (
        classifier.predict(image)
    )

    return {
        "filename": file.filename,
        "predicted_class_id": predicted_class_id,
        "predicted_class": predicted_class
    }


# =========================================================
# RNN / LSTM Text Generation Endpoint
# =========================================================

@app.post("/generate_with_rnn")
def generate_with_rnn(
    request: TextGenerationRequest
):
    seed_text = request.start_word

    if not seed_text:
        raise HTTPException(
            status_code=400,
            detail="start_word cannot be empty."
        )

    for char in seed_text:
        if char not in rnn_stoi:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Character '{char}' is not "
                    "in the RNN model vocabulary."
                )
            )

    generated_text = generate_text_rnn(
        model=rnn_model,
        seed_text=seed_text,
        stoi=rnn_stoi,
        itos=rnn_itos,
        device=device,
        length=request.length
    )

    return {
        "generated_text": generated_text
    }

@app.get("/generate_image")
def generate_image():
    image_buffer = (
        assignment3_generator.generate_image()
    )

    return StreamingResponse(
        image_buffer,
        media_type="image/png"
    )

@app.get("/generate_diffusion_image")
def generate_diffusion_image():
    image_buffer = diffusion_generator.generate_image(
        diffusion_steps=20
    )

    return StreamingResponse(
        image_buffer,
        media_type="image/png"
    )
@app.get("/generate_energy_image")
def generate_energy_image():
    image_buffer = energy_generator.generate_image(
        steps=20,
        step_size=10.0,
        noise_std=0.005
    )

    return StreamingResponse(
        image_buffer,
        media_type="image/png"
    )