# 🤖 Assistant Chatbot Intelligent avec FastAPI & Hugging Face basé sur ma Personne

> Un chatbot sémantique rapide et léger reposant sur la similarité de phrases avec `sentence-transformers/all-MiniLM-L6-v2`, propulsé par **FastAPI** et l’**Inference API de Hugging Face** ⚡

---

## 🚀 Aperçu

Ce projet implémente un **chatbot basé sur les similarités sémantiques** :  
il compare la question de l’utilisateur avec un corpus de questions pré-embeddées et renvoie la réponse la plus pertinente.

Le modèle utilisé (`all-MiniLM-L6-v2`) est rapide, léger (384 dimensions) et accessible via l’API Hugging Face — aucun modèle lourd n’est stocké localement !

---

## 🧠 Fonctionnement

1. Les embeddings des questions du corpus sont pré-calculés (ou calculés au premier lancement).  
2. Lorsqu’un utilisateur envoie une requête :
   - La question est transformée en vecteur via `InferenceClient`.
   - Une **similarité cosinus** est calculée avec toutes les questions existantes.
   - La réponse la plus proche est renvoyée si la similarité dépasse un seuil.

---

## 🧩 Architecture

chatbot/
│
├── hf.py # API principale FastAPI
├── chatbot_roberta/
│ ├── questions.pkl # Liste des questions du corpus
│ ├── responses.pkl # Réponses associées
│ ├── labels.pkl # Labels des questions
│ └── corpus_emb.npy # Embeddings (auto-générés si absents)
│
├── static/ # Fichiers statiques (CSS, JS)
├── templates/ # Templates HTML (Jinja2)
├── requirements.txt # Dépendances du projet
└── README.md # Documentation


---

## ⚙️ Installation complète (étape par étape)

### 🧩 1️⃣ Prérequis

- **Python 3.8+** (idéalement 3.9 ou plus)
- Une **clé d’accès Hugging Face** (gratuite)
- **requirements.txt** 
---