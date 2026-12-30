import os, numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")


# get embedding of a text from embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )
    return response.data[0].embedding

# get cosine similarity b/w two vectors
def cosine_sim(emb1, emb2):
    dot_prod = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)

    return dot_prod/(norm1*norm2)

# Load the document
def load_doc(folder=KB_FOLDER):
    documents = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source" : filename,
                    "text" : f.read(),
                }
            )
    return documents

# adding embedding in documents
def add_embeddings(documents):
    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["vector"] = vector

    return documents

# Search method to search for top_k documents similar to user_query
def search(query, documents, top_k=3):
    query_vector = get_embedding(query)

    results = []
    for doc in documents:
        score = cosine_sim(query_vector, doc["vector"])
        results.append(
            {
                "score" : float(score),
                "source" : doc["source"],
                "text" : doc["text"],
                "size" : len(doc["text"])
            }
        )

    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]

# testing method
def test(user_query, documents, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(user_query, documents, top_k)

    for r in results:
        print(f"{r['score']:.2f} - {r['source']} - {r['size']} characters")


# lets start testing
documents = load_doc()
documents = add_embeddings(documents)

print(f"{len(documents)} documents have been embedded.\n")

user_query = "How many days I will get for maternity leave?"
test(user_query, documents, 3)