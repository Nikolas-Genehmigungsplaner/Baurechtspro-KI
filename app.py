import os
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# === Konfiguration ===
load_dotenv(".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("❌ Kein GEMINI_API_KEY gefunden! Bitte in .env Datei setzen.")


genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "models/gemini-1.5-pro-latest"

# Embeddings/DB einmalig laden (nicht pro Anfrage)
embedding_fn = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory="./chroma_db_nccn", embedding_function=embedding_fn)

# === FastAPI-App ===
app = FastAPI(title="Baurechtspro RAG API")

# CORS: für Tests offen; für Produktion deine Wix-Domain eintragen!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # z.B. ["https://deineseite.wixsite.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str

def build_prompt(query: str, context: str) -> str:
    escaped = context.replace("'", "").replace('"', "").replace("\n", " ")
    return f"""
Du bist eine hilfreiche und genaue KI für deutsches Baurecht.

- Nutze fachlich nur den Inhalt der bereitgestellten PDFs: BauGB, BauO-NRW-2018, GeltungssatzungNJ-stand-2011.
- Antworte präzise auf Deutsch und belege mit Quelle und Paragraph(en).
- Nenne mehrere Quellen, wenn vorhanden. Stichpunkte sind ok.

Frage: {query}
Kontext: {escaped}

Antwort (mit Quellenangabe am Ende):
"""

def retrieve_context(query: str, k: int = 7) -> str:
    results = vector_db.similarity_search(query, k=k)
    return "\n".join(r.page_content for r in results)

def llm_answer(prompt: str) -> str:
    model = genai.GenerativeModel(model_name=MODEL_NAME)
    out = model.generate_content(prompt)
    return getattr(out, "text", out.candidates[0].content.parts[0].text)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(body: AskRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, detail="question darf nicht leer sein")
    context = retrieve_context(question)
    prompt = build_prompt(question, context)
    answer = llm_answer(prompt)
    return {"answer": answer}
