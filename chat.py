import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- Configuration ---
VECTORSTORE_DIR = "vectorstore"
MODEL_NAME = "openai/gpt-4o-mini"  # modèle OpenRouter (cheap et efficace)

# --- Embeddings (même modèle que l'ingestion) ---
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    openai_api_base=os.getenv("OPENAI_API_BASE"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

# --- Chargement de la base vectorielle ---
vectorstore = Chroma(
    persist_directory=VECTORSTORE_DIR,
    embedding_function=embeddings,
)
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5},  # récupère les 5 chunks les plus pertinents
)

# --- Prompt financier ---
PROMPT_TEMPLATE = """
Tu es un assistant financier expert. Tu analyses des rapports annuels d'entreprises.
Réponds uniquement en te basant sur le contexte fourni ci-dessous.
Si l'information n'est pas dans le contexte, dis-le clairement sans inventer.

Contexte extrait du rapport annuel :
{context}

Question : {question}

Réponse précise et structurée :
"""

prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

# --- LLM via OpenRouter ---
llm = ChatOpenAI(
    model=MODEL_NAME,
    openai_api_base=os.getenv("OPENAI_API_BASE"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,  # 0 = réponses factuelles, pas créatives
)

# --- Chaîne RAG ---
def format_docs(docs):
    """Formate les chunks récupérés en un seul bloc de texte."""
    return "\n\n---\n\n".join([
        f"[Source : {doc.metadata.get('source_file', 'inconnu')} — page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in docs
    ])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- Interface de chat ---
def chat():
    print("=== FinanceBot — Analyse de rapports annuels ===")
    print("Tape 'quit' pour quitter.\n")

    while True:
        question = input("Ta question : ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("Au revoir !")
            break

        if not question:
            continue

        print("\nRecherche en cours...\n")
        try:
            response = rag_chain.invoke(question)
            print(f"Réponse :\n{response}\n")
            print("-" * 60 + "\n")
        except Exception as e:
            print(f"Erreur : {e}\n")

if __name__ == "__main__":
    chat()