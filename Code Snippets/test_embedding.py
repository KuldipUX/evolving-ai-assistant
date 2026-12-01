from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY")
)


response = client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=["I am a good boy","Python is a good programming language","He is a good coder"]
)       

for i, emb in enumerate(response.data):
    print(f"Embedding {i} length: {len(emb.embedding)}")
