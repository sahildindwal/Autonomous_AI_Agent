import os, numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )
    return response.data[0].embedding

def cosine_sim(emb1, emb2):
    dot_prod = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)

    return dot_prod/(norm1*norm2)

text1 = "What is sick leave policy?"
text2 = "I want to know about holiday policy."
text3 = "I want to know about the juiciest fruit which doctors recommend for health."
text4 = "Apple is very healthy fruit. One should eat apple everyday to keep themselves fit."

emb1 = get_embedding(text3)
emb2 = get_embedding(text4)

sim = cosine_sim(emb1, emb2)
print(f"Similarity: {sim:.2f}")