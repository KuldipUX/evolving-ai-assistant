
from openai import OpenAI
import os
import numpy as np
from dotenv import load_dotenv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(A, B):
    dot_prod = np.dot(A, B)
    norm_a = np.linalg.norm(A)
    norm_b = np.linalg.norm(B)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_prod / (norm_a * norm_b)


text1 = "Python is a good programming language"
text2 = "Python is used to write AI related code snippets"
text3 = "I love eating apples every morning"

embedding1 = get_embedding(text1)
embedding2 = get_embedding(text2)
embedding3 = get_embedding(text3)

similarity1 = cosine_similarity(embedding1, embedding2)
similarity2 = cosine_similarity(embedding1, embedding3)
similarity3 = cosine_similarity(embedding2, embedding3)

print(f"Similarity between text1 and text2: {similarity1}")
print(f"Similarity between text1 and text3: {similarity2}")
print(f"Similarity between text2 and text3: {similarity3}")
