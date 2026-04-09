import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# --- Configuration ---
PDF_DIR = "data"          # dossier contenant tes PDFs
VECTORSTORE_DIR = "vectorstore"  # où ChromaDB sera sauvegardé
CHUNK_SIZE = 1000         # taille de chaque morceau (en caractères)
CHUNK_OVERLAP = 150       # chevauchement entre morceaux

# --- Embeddings via OpenRouter ---
# On utilise un modèle d'embedding OpenAI compatible
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    openai_api_base=os.getenv("OPENAI_API_BASE"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

def load_pdfs(directory: str):
    """Charge tous les PDFs d'un dossier."""
    documents = []
    pdf_files = [f for f in os.listdir(directory) if f.endswith(".pdf")]

    if not pdf_files:
        print("Aucun PDF trouvé dans le dossier 'data/'.")
        return []

    for filename in pdf_files:
        path = os.path.join(directory, filename)
        print(f"Chargement : {filename}")
        loader = PyMuPDFLoader(path)
        docs = loader.load()
        # Ajouter le nom du fichier source dans les métadonnées
        for doc in docs:
            doc.metadata["source_file"] = filename
        documents.extend(docs)
        print(f"  → {len(docs)} pages chargées")

    return documents

def split_documents(documents):
    """Découpe les documents en chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"\nTotal : {len(chunks)} chunks créés depuis {len(documents)} pages")
    return chunks

def create_vectorstore(chunks):
    """Crée et sauvegarde la base vectorielle ChromaDB."""
    print("\nCréation des embeddings et stockage dans ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR,
    )
    vectorstore.persist()
    print(f"Base vectorielle sauvegardée dans '{VECTORSTORE_DIR}/'")
    return vectorstore

if __name__ == "__main__":
    print("=== FinanceBot — Ingestion des PDFs ===\n")

    # Étape 1 : Charger les PDFs
    documents = load_pdfs(PDF_DIR)
    if not documents:
        exit(1)

    # Étape 2 : Découper en chunks
    chunks = split_documents(documents)

    # Étape 3 : Créer la base vectorielle
    vectorstore = create_vectorstore(chunks)

    print("\nIngestion terminée ! Tu peux maintenant lancer le chatbot.")