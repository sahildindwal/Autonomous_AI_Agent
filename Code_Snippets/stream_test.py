import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[{"role" : "user", "content" : "Explain what an API is in 100 words. Also no need to mention the number of words used."}],
    stream=True
)

full_response = ""  # will use this full_response to append in msg for history for llm

for chunk in stream:
    #safety check
    if not chunk.choices:  # some servers send chunks with no choices
        continue

    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
        full_response += piece

## but now the problem is when tools will be needed, then data will be given in form of stream/chunks for calling the
## function/tools which we do not want.