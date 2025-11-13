from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle
import os
from huggingface_hub import InferenceClient

# === CONFIGURATION HUGGING FACE ===
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError(
        "⚠️  Variable d'environnement HF_TOKEN non définie. "
        "Fais: export HF_TOKEN='ta_cle_HuggingFace' avant de lancer le serveur."
    )

client = InferenceClient(api_key=HF_TOKEN)
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# === CHARGEMENT DES QUESTIONS ET RESPONSES ===
DATA_DIR = "./chatbot_roberta"
questions_file = os.path.join(DATA_DIR, "questions.pkl")
responses_file = os.path.join(DATA_DIR, "responses.pkl")
labels_file = os.path.join(DATA_DIR, "labels.pkl")
corpus_emb_file = os.path.join(DATA_DIR, "corpus_emb.npy")

with open(questions_file, "rb") as f:
    questions = pickle.load(f)
with open(responses_file, "rb") as f:
    responses = pickle.load(f)
with open(labels_file, "rb") as f:
    labels = pickle.load(f)

# === VERIFIER SI LE CORPUS EXISTE OU LE CALCULER ===
if os.path.exists(corpus_emb_file):
    print("✅ Corpus existant trouvé, chargement de corpus_emb.npy...")
    corpus_emb = np.load(corpus_emb_file)
else:
    print("⚠️ Corpus non trouvé, calcul des embeddings via InferenceClient...")
    corpus_emb_list = []
    for q in questions:
        emb = np.array(client.feature_extraction(q, model=MODEL_ID))
        if emb.ndim == 2:
            emb = np.mean(emb, axis=0)
        corpus_emb_list.append(emb)
    corpus_emb = np.vstack(corpus_emb_list)
    np.save(corpus_emb_file, corpus_emb)
    print("✅ Corpus calculé et sauvegardé dans corpus_emb.npy")


# === FONCTION D'EMBEDDING POUR LES QUERIES ===
def get_embedding(text: str) -> np.ndarray:
    emb_list = client.feature_extraction(text, model=MODEL_ID)
    arr = np.array(emb_list)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=0, keepdims=True)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    else:
        raise Exception(f"Format inattendu : {arr.shape}")
    return arr


# === FASTAPI APP ===
app = FastAPI(title="Chatbot", description="API Chatbot via HF InferenceClient", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# === MODEL D'ENTRÉE ===
class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    threshold: float = 0.5


# === ENDPOINT CHATBOT ===
@app.post("/chatbot")
async def ask(req: QueryRequest):
    query_emb = get_embedding(req.question)
    sims = cosine_similarity(query_emb, corpus_emb)[0]

    top_idx = sims.argsort()[-req.top_k:][::-1]
    best_idx = top_idx[0]
    best_score = sims[best_idx]

    if best_score < req.threshold:
        return {
            "response": "Je ne suis pas sûr de comprendre votre question. Pouvez-vous reformuler ?",
            "label": 0,
            "similarity": float(best_score)
        }

    return {
        "response": responses[best_idx],
        "label": int(labels[best_idx]),
        "similarity": float(best_score)
    }


# === PAGE WEB ===
@app.get("/chatbotv", response_class=HTMLResponse)
async def get_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
