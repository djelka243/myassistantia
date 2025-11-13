from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

# Charger le modèle et tokenizer localement
MODEL_DIR = "./models/roberta-base-nli-stsb-mean-tokens" 
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModel.from_pretrained(MODEL_DIR)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Charger les données du chatbot
DATA_DIR = "./chatbot_roberta"
corpus_emb = np.load(os.path.join(DATA_DIR, 'corpus_emb.npy'))

with open(os.path.join(DATA_DIR, 'questions.pkl'), 'rb') as f:
    questions = pickle.load(f)
with open(os.path.join(DATA_DIR, 'responses.pkl'), 'rb') as f:
    responses = pickle.load(f)
with open(os.path.join(DATA_DIR, 'labels.pkl'), 'rb') as f:
    labels = pickle.load(f)

# Fonction d'embedding
def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        output = model(**inputs)
        embedding = output.last_hidden_state[:, 0, :]
    return embedding.cpu().numpy()

# FastAPI app
# === FASTAPI SETUP ===
app = FastAPI(title="Chatbot", description="API Chatbot de Jessy Djonga", version="1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    threshold: float = 0.5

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

@app.get("/chatbotv", response_class=HTMLResponse)
async def get_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
