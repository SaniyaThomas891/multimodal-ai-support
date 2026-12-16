
from pathlib import Path
from io import BytesIO
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18
from torchvision import transforms

from PIL import Image

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
    Form
)

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from groq import Groq


# ============================================================
# 1. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(title="Multimodal AI Customer Support API")


# ============================================================
# 2. SELECT CPU OR GPU
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR
    / "notebooks"
    / "models"
    / "resnet18_finetuned_best.pth"
)

QDRANT_PATH = PROJECT_DIR / "qdrant_storage"

COLLECTION_NAME = "support_documents_v2"


# ============================================================
# 4. LOAD TRAINED RESNET18 MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

selected_classes = checkpoint["selected_classes"]

model = resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(selected_classes)
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)

model.eval()


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 6. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(PROJECT_DIR / ".env")

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise RuntimeError(
        "GROQ_API_KEY not found in .env file"
    )


# ============================================================
# 7. INITIALIZE GROQ CLIENT
# ============================================================

groq_client = Groq(
    api_key=groq_api_key
)


# ============================================================
# 8. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=str(device)
)


# ============================================================
# 9. LOAD CROSS-ENCODER RERANKER
# ============================================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device=str(device)
)


# ============================================================
# 10. CONNECT TO PERSISTENT QDRANT DATABASE
# ============================================================

client = QdrantClient(
    path=str(QDRANT_PATH)
)

# Verify that the collection exists
if not client.collection_exists(COLLECTION_NAME):
    raise RuntimeError(
        f"Qdrant collection '{COLLECTION_NAME}' does not exist."
    )

collection_info = client.get_collection(
    collection_name=COLLECTION_NAME
)

print("RAG components initialized successfully!")

print(
    "Documents in Qdrant:",
    collection_info.points_count
)


# ============================================================
# 11. HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Multimodal AI Customer Support API is running"
    }


# ============================================================
# 12. IMAGE DAMAGE PREDICTION FUNCTION
# ============================================================

def predict_damage_from_image(image: Image.Image):

    image = image.convert("RGB")

    image_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_index = probabilities.max(
            dim=1
        )

    return {
        "predicted_damage": selected_classes[
            predicted_index.item()
        ],
        "confidence": round(
            confidence.item() * 100,
            2
        )
    }


# ============================================================
# 13. IMAGE PREDICTION API ENDPOINT
# ============================================================

@app.post("/predict")
async def predict_damage(file: UploadFile = File(...)):

    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:

        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image."
        )

    try:

        image_bytes = await file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    return predict_damage_from_image(image)


# ============================================================
# 14. CUSTOMER SUPPORT RAG FUNCTION
# ============================================================


# ============================================================
# 14. CUSTOMER SUPPORT RAG FUNCTION
# ============================================================

def ask_customer_support(
    question: str,
    damage_prediction: str = None
):

    # Step 1: Prepare the retrieval query
    retrieval_query = question

    if damage_prediction:
        retrieval_query = (
            f"Detected product damage: {damage_prediction}. "
            f"Customer question: {question}"
        )

    # Step 2: Convert question into an embedding
    question_embedding = embedding_model.encode(
        retrieval_query
    )

    # Step 3: Retrieve top 5 documents from Qdrant
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_embedding.tolist(),
        limit=5
    ).points

    # Step 4: Handle empty search results
    if not search_results:
        return {
            "question": question,
            "context": "",
            "answer": (
                "I could not find relevant information "
                "in the support policy."
            )
        }

    # Step 5: Prepare question-document pairs
    pairs = [
        (retrieval_query, result.payload["text"])
        for result in search_results
    ]

    # Step 6: Rerank retrieved documents
    rerank_scores = reranker.predict(pairs)

    reranked_results = sorted(
        zip(rerank_scores, search_results),
        key=lambda x: x[0],
        reverse=True
    )

    # Step 7: Select the best document
    top_results = reranked_results[:1]

    context = "\n\n".join(
        result.payload["text"]
        for score, result in top_results
    )

    # Step 8: Generate answer using Groq
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer support assistant. "
                    "Answer using only the provided policy information. "
                    "Do not invent policy rules. "
                    "Do not guarantee return or replacement approval. "
                    "If the information is insufficient, say so."
                )
            },
            {
                "role": "user",
                "content": f"""
Policy information:

{context}

Customer question:

{question}

Image classification result:

{damage_prediction if damage_prediction else "No image provided"}
"""
            }
        ],
        temperature=0.2
    )

    # Step 9: Return the answer
    return {
        "question": question,
        "context": context,
        "answer": response.choices[0].message.content
    }



# ============================================================
# 15. CUSTOMER SUPPORT API ENDPOINT
# ============================================================

@app.post("/ask")
def customer_support(question: str = Form(...)):

    if not question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = ask_customer_support(question)

        return result

    except Exception as e:

        print(
            "Customer support error:",
            str(e)
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process your support question."
        )


# ============================================================
# 16. COMBINED MULTIMODAL CUSTOMER SUPPORT ENDPOINT
# ============================================================


# ============================================================
# 16. COMBINED MULTIMODAL CUSTOMER SUPPORT ENDPOINT
# ============================================================

@app.post("/customer-support")
async def multimodal_customer_support(
    question: str = Form(...),
    file: UploadFile = File(...)
):

    # Step 1: Validate customer question
    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Step 2: Validate image format
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image."
        )

    # Step 3: Read and validate image
    try:
        image_bytes = await file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # Step 4: Run damage prediction and RAG
    try:
        damage_result = predict_damage_from_image(image)

        damage_prediction = damage_result["predicted_damage"]

        support_result = ask_customer_support(
            question=question,
            damage_prediction=damage_prediction
        )

        # Step 5: Return combined results
        return {
            "damage_analysis": damage_result,
            "customer_support": support_result
        }

    except Exception as e:
        print("Multimodal support error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Unable to process the customer-support request."
        )


