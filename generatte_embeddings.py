from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os

# 1️⃣ Ordner, in dem deine PDFs liegen
pdf_folder = './pdfs'  # erstelle diesen Ordner und lege deine PDFs hinein

# 2️⃣ Alle PDFs im Ordner laden
loaders = []
for filename in os.listdir(pdf_folder):
    if filename.endswith('.pdf'):
        loaders.append(PyPDFLoader(os.path.join(pdf_folder, filename)))

docs = []
for loader in loaders:
    docs.extend(loader.load())

# 3️⃣ Texte in kleinere Chunks aufteilen
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = text_splitter.split_documents(docs)

# 4️⃣ Embeddings erstellen
embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}  # 'cuda' wenn du GPU hast
)

# 5️⃣ In Chroma abspeichern
vectorstore = Chroma.from_documents(docs, embedding_function, persist_directory="./chroma_db_nccn")

# 6️⃣ Anzahl gespeicherter Chunks ausgeben
print(f"✅ Anzahl der Chunks in der Datenbank: {vectorstore._collection.count()}")
