import os
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS
from types import SimpleNamespace  # to create objects

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[{"role" : "user", "content" : "What is the weather of Delhi and Pune?"}],
    tools=TOOLS,
    stream=True,
)

calls = {}  # index -> tool call being built

for chunk in stream:
    if not chunk.choices:  # some servers send chunks with no choices
        continue

    delta = chunk.choices[0].delta

    for tc in (delta.tool_calls or []):    # or [] to handle if no tool_calls are present
        obj = calls.setdefault(  #setdefault(first,second) choses first if present else second
            tc.index,
            SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
        )
        if tc.id:
            obj.id = tc.id
        if tc.function and tc.function.name:
            obj.function.name += tc.function.name
        if tc.function and tc.function.arguments:
            obj.function.arguments += tc.function.arguments

calls_list = []
for key in sorted(calls):
    calls_list.append(calls[key])

# now we can call 'run_tool(tool_call)' without any problem ( where tool_call is iteration over call_list)