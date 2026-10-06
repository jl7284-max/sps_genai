from fastapi import FastAPI
from pydantic import BaseModel

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel

from fastapi import UploadFile, File
from app.image_classifier import ImageClassifier

app = FastAPI()
image_classifier = ImageClassifier(
    model_path="assignment2_cnn.pth"
)

# -------------------------
# Bigram Model
# -------------------------

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )

    return {"generated_text": generated_text}


# -------------------------
# Word Embedding Model
# -------------------------

embedding_model = EmbeddingModel()


class EmbeddingRequest(BaseModel):
    word: str


@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = embedding_model.calculate_embedding(request.word)

    return {
        "word": request.word,
        "dimension": len(embedding),
        "embedding": embedding
    }

@app.post("/classify")
async def classify_image(
    file: UploadFile = File(...)
):
    image_bytes = await file.read()

    prediction = image_classifier.predict(
        image_bytes
    )

    return {
        "filename": file.filename,
        "predicted_class_id": prediction["class_id"],
        "predicted_class": prediction["class_name"]
    }