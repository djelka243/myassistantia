from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

# === CONFIGURATION DES CHEMINS ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "chatbot_roberta")

# === CHARGEMENT DES DONNÉES DU CHATBOT ===
corpus_emb = np.load(os.path.join(DATA_DIR, 'corpus_emb.npy'))

with open(os.path.join(DATA_DIR, 'questions.pkl'), 'rb') as f:
    questions = pickle.load(f)
with open(os.path.join(DATA_DIR, 'responses.pkl'), 'rb') as f:
    responses = pickle.load(f)
with open(os.path.join(DATA_DIR, 'labels.pkl'), 'rb') as f:
    labels = pickle.load(f)

# === MAPPING TEXTE → EMBEDDING ===
question_to_emb = {q: corpus_emb[i] for i, q in enumerate(questions)}

# === FASTAPI SETUP ===
app = FastAPI(title="Chatbot", description="API Chatbot de Jessy Djonga", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # adapter selon ton front
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Static et templates
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# === SCHÉMA DE REQUÊTE ===
class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    threshold: float = 0.5

# === ROUTE POST CHATBOT ===
@app.post("/chatbot")
async def ask(req: QueryRequest):
    question = req.question.strip()

    # Vérifie si la question existe dans le mapping
    if question not in question_to_emb:
        return {
            "response": "Je ne suis pas sûr de comprendre votre question. Pouvez-vous reformuler ?",
            "label": 0,
            "similarity": 0.0
        }

    query_emb = question_to_emb[question].reshape(1, -1)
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

# === ROUTE GET HTML ===
@app.get("/chatbotv", response_class=HTMLResponse)
async def get_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
