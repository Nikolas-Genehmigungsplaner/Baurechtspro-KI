import os
import signal
import sys
import warnings

import google.generativeai as genai
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# API-Key aus der Umgebung laden (vorher in der Shell setzen!)
#   export GEMEINI_API_KEY="AIzaSyD-..."
GEMEINI_API_KEY = os.getenv("GEMEINI_API_KEY")

GEMEINI_API_KEY = "AIzaSyDcs-_7-BG7UG5jXCGcrYWQegethmRQQJw"

genai.configure(api_key=GEMEINI_API_KEY)


# Modell automatisch wählen
def pick_model(preferred="gemini-2.0-pro"):
    available = []
    for model in genai.list_models():
        if "generateContent" in model.supported_generation_methods:
            available.append(model.name)

    if not available:
        print("❌ Keine passenden Modelle gefunden!")
        sys.exit(1)

    if preferred in available:
        print(f"✅ Verwende bevorzugtes Modell: {preferred}")
        return preferred
    else:
        print(f"⚠️ Bevorzugtes Modell '{preferred}' nicht verfügbar. Verwende stattdessen: {available[0]}")
        return available[0]


MODEL_NAME = pick_model()  # hier wählst du dein Modell


def signal_handler(sig, frame):
    print('\nDanke fürs Benutzen von Baurechtspro KI. :)')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)


def generate_rag_prompt(query, context):
    escaped = context.replace("'", "").replace('"', "").replace("\n", " ")
    prompt = f"""
Du bist eine hilfreiche und informative KI, die Fragen mit Hilfe des unten stehenden Kontextes beantwortet 
und falls nötig mit eigenem Fachwissen ergänzt.

- Nutze fachlich nur den inhalt der bereitgestellten PDFs: BauGB und BauO-NRW-2018 und GeltungssatzungNJ-stand-2011
- Antworte fachlich korrekt und belege deine Antworten mit den entsprechenden Paragrafen und Gesetzbüchern.  
- Falls es mehrere Quellen gibt, nenne alle.  
- Führe konkrete Zahlen an, falls vorhanden.  
- Interpretiere die Frage im weitesten Sinne.  
- Nutze eine freundliche, aber professionelle Sprache.  
- Falls sinnvoll, liste die Aspekte der Antwort stichpunktartig auf.  

⚠️ Wichtig: Nenne am Ende IMMER die Quelle(n) und Paragraph(en), falls vorhanden.  

Frage: {query}  
Kontext: {escaped}  

Antwort:
"""
    return prompt


def get_relevant_context_from_db(query):
    context = ""
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma(persist_directory="./chroma_db_nccn", embedding_function=embedding_function)
    search_results = vector_db.similarity_search(query, k=7)
    for result in search_results:
        context += result.page_content + "\n"
    return context


def generate_answer(prompt):
    model = genai.GenerativeModel(model_name=MODEL_NAME)
    answer = model.generate_content(prompt)

    # Unterschiedliche SDK-Versionen: .text oder strukturiert
    try:
        return answer.text
    except AttributeError:
        return answer.candidates[0].content.parts[0].text


warnings.filterwarnings("ignore")

# Begrüßungstext
welcome_text = generate_answer("Bitte stell dich kurz als die Baurechtspro KI vor.")
print(welcome_text)

# Hauptloop
while True:
    print("-----------------------------------------------------------------------\n")
    print("Wie kann ich dir weiterhelfen?")
    query = input("Frage: ")

    context = get_relevant_context_from_db(query)
    prompt = generate_rag_prompt(query=query, context=context)
    answer = generate_answer(prompt=prompt)
    print(answer)
