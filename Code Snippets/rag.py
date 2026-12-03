import json
import os
import re
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY", "ollama")
)

embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")
KB_FOLDER = os.getenv("KB_FOLDER", str(BASE_DIR / "knowledge_base"))
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE", str(BASE_DIR / "vector_store.json"))

def load_document(folder=KB_FOLDER):
    documents = []
    folder_path = Path(folder)
    if not folder_path.is_absolute():
        folder_path = BASE_DIR / folder_path

    for file_path in sorted(folder_path.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "text": text,
            "source": file_path.name,
            "size": len(text),
        })
    return documents

#Get the embedding of a text from Embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model=embed_model,
        input=text
    )
    return response.data[0].embedding

#Get the cosine similarity between two vectors
def cosine_similarity(A, B):
    dot_prod = np.dot(A, B)
    norm_a = np.linalg.norm(A)
    norm_b = np.linalg.norm(B)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_prod / (norm_a * norm_b)


#add embeddings in the chunks
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector
    return chunks

#Search method to search the top_k chunks for a user_query
def search(query, chunks, top_k=3):
    query_vector = get_embedding(query)
    similarities = []
    for chunk in chunks:
        similarity = cosine_similarity(query_vector, chunk["vector"])
        result = chunk.copy()
        result["score"] = float(similarity)
        similarities.append((similarity, result))
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in similarities[:top_k]]

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

#Takes one file and creates one chunk for each section.
def chunk_document(document):
    text = document["text"]
    if not text.strip():
        return []

    sections = [
        section.strip()
        for section in re.split(r"\n\s*\n", text.strip())
        if section.strip()
    ]

    chunks = []
    for chunk_id, section in enumerate(sections):
        chunks.append({
            "text": section,
            "source": document["source"],
            "chunk_id": chunk_id,
            "size": len(section),
        })
    return chunks


def create_chunks(folder=KB_FOLDER):
    documents = load_document(folder)
    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks


if __name__ == "__main__":
    if Path(VECTOR_STORE_FILE).is_file():
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} embedded chunks from the vector store")
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Embedded and saved {len(chunks)} chunks")

    user_query = "How many days I will get for maternity leave ?"
    test(user_query, chunks, 3)


def load_chunks():
    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} embedded chunks from the vector store")
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Embedded and saved {len(chunks)} chunks")
    return chunks

chunks = load_chunks()

#search for a user query
def search(query, top_k=3):
    results = search(query, chunks, top_k)
    for r in results:
        print(f"{r['score']:.2f} - {r['source']}: {r['text']}")
