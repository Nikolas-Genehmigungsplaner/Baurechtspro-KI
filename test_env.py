from dotenv import load_dotenv
import os
from pathlib import Path

# Absoluter Pfad zur .env Datei
dotenv_path = Path("/Users/nikolasjeromin/Desktop/Genehmigungsplaner KI/ai chatbot-v02/.env")
load_dotenv(dotenv_path=dotenv_path)

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    print("✅ GEMINI_API_KEY gefunden!")
    print("Dein Key:", api_key)
else:
    print("❌ Kein GEMINI_API_KEY gefunden. Bitte .env prüfen.")
