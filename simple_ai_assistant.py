#standart library imports
import os

# Third-party imports
from openai import OpenAI
from dotenv import load_dotenv

# Local modules
from tools import TOOLS, run_tool
from Utilities.utilities import log

load_dotenv()

MAX_STEPS = 10

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

messages.append(
    {
        "role":"system",
        "content":"You are really good in formatting replies. Before giving or generating output make sure to format the reply so that it looks well formed sentences."
    }
)

while True:
    user_input = input("\nYOU: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append(
        {
            "role":"user",
            "content":user_input
        }
    )


    #chained tool calling
    for steps in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS,
        )
        
        
        msg = response.choices[0].message

        if not msg.tool_calls:
            break

        log(f"Step {steps+1}: model requested {len(msg.tool_calls)} tool calls.")

        messages.append(msg)

        for tool_call in msg.tool_calls:
            result = run_tool(tool_call)
            messages.append({
                "role" : "tool",
                "tool_call_id" : tool_call.id,
                "content" : str(result)
            })

    else:
        #Ran out of max_steps : the model never gave the fianl answer
        fallback = "Sorry, I could not finish this within the step limit."
        messages.append({
            "role" : "assistant",
            "content" : fallback
        })
        print("Assistant: " + fallback)
        continue

    messages.append({
        "role" : "assistant",
        "content" : msg.content
    })

    print("Assistant: " + (msg.content or ""))