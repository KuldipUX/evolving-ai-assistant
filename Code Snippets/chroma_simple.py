import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
VECTOR_DB_PATH = Path(os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db")))
COLLECTION_NAME = "zorvex_technology"

HNSW_CONFIGURATION = {
    "hnsw": {
        "space": "cosine",
        "ef_construction": 100,
        "ef_search": 100,
        "max_neighbors": 16,
    }
}

chunks = {
    "c0": "Leave Policy:Maternity Leave\nMaternity leave is available to female employees for a period of 26 weeks. It can be availed up to 8 weeks before the expected delivery date and the remaining leave can be taken after childbirth.",
    "c1": "Medical policy - Maternity Cover\nThe company provides maternity cover under its medical insurance policy. Female employees can claim medical expenses related to pregnancy and childbirth, subject to the terms and conditions of the policy.",
    "c2": "Travel expense - Reimbursement\nEmployees can claim reimbursement for travel expenses incurred during official business trips. The reimbursement process requires submission of valid receipts and adherence to the company's travel policy.",
    "c3": "Tech Docs - deployment Windows\nThe deployment process for Windows applications involves several steps, including packaging the application, configuring the deployment environment, and executing the deployment script. It is important to follow best practices to ensure a smooth deployment, allowed on Tuesday and Thursday only between 10am to 4pm.",
}


def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


def main() -> None:
    chroma = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
    collection = chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration=HNSW_CONFIGURATION,
    )

    ids = list(chunks)
    documents = list(chunks.values())
    embeddings = [get_embedding(document) for document in documents]
    collection.upsert(ids=ids, documents=documents, embeddings=embeddings)

    query = "When is the production deployment allowed?"
    results = collection.query(
        query_embeddings=[get_embedding(query)],
        n_results=1,
    )
    print(results)


if __name__ == "__main__":
    main()
