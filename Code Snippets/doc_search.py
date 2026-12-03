import os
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


#add embeddings in the documents
def add_embeddings(documents):
    for document in documents:
        vector = get_embedding(document["text"])
        document["vector"] = vector
    return documents

#Search method to search the top_k documents for a user_query
def search(query, documents, top_k=3):
    query_vector = get_embedding(query)
    similarities = []
    for document in documents:
        similarity = cosine_similarity(query_vector, document["vector"])
        result = document.copy()
        result["score"] = float(similarity)
        similarities.append((similarity, result))
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in similarities[:top_k]]

#testing methods
def test(user_query,documents,top_k=3):
    print(f"User Query: {user_query}")
    results = search(user_query, documents, top_k)
    for r in results:
        print(f" {r['score']:.2f}-{r['source']} - {r['size']} characters")

#Let's start testing
documents = load_document()
documents = add_embeddings(documents)


print(f"We have embedded {len(documents)} documents")

user_query = "How many days I will get for maternity leave ?"
test(user_query, documents, 3)