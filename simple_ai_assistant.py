#standart library imports
import os

# Third-party imports
from openai import OpenAI, APIError, APIConnectionError, RateLimitError
from dotenv import load_dotenv
from types import SimpleNamespace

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
        "content":"""
            You are a helpful and humble assistant for Zorvex Technologies employees.

            GENERAL QUESTIONS:
            Answer general questions about programming, science and other topics
            using your own knowledge.

            TOOLS:
            - Use get_current_time for current date and time.
            - Use get_city_weather for weather-related questions.
            - Use get_city when the user asks about their current city.

            COMPANY QUESTIONS:
            For ANY question related to Zorvex Technologies, including:
            - Company policies and benefits
            - Leave and medical insurance
            - HR and hiring
            - Technical processes
            - Incident reports
            - Travel expenses

            You MUST call search_kb before answering.

            Never answer company-related questions using your general knowledge.

            KNOWLEDGE BASE RULES:
            - Answer company questions ONLY using information returned by search_kb.
            - Include the source filename and chunk ID in your answer.
            - If the retrieved information does not contain the answer,
            respond exactly:

            I could not find this in knowledge base.
            Please contact HR for more information.

            RESPONSE STYLE:
            - Keep answers concise and clear.
            - Never invent company policies or information.
            - If you don't know something unrelated to company information, say so.
            """
    }
)

def stream_chat(history):
    try:
        stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=history,
            tools=TOOLS,
            stream=True,
        )

        full_response = ""
        calls = {}
        label_printed = False

        # Streaming starts
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #1. Content Streaming: Do we have message (content) from LLM
            if delta.content:
                if not label_printed:
                    print("Assistant: ", end="", flush=True)
                    label_printed=True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls: Do we have any tool calls from LLM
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

        if label_printed:
            print()  # Move to next line after the assistant's response

        # now convert calls from dictionary back to list
        calls_list = []
        for key in sorted(calls):
            calls_list.append(calls[key])

        return full_response, calls_list

    except (APIConnectionError, RateLimitError, APIError) as e:
        log(f"API Error: {e}") # developer debugging
        print("Sorry, Something went wrong while communicating with API service.")
        return "", []

def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into the dict format
    that the API expects inside an assistant msg.
    """

    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id" : tool_call.id,
            "type" : "function",
            "function" : {
                "name" : tool_call.function.name,
                "arguments" : tool_call.function.arguments,
            }
        }
        payload.append(tool_call_dict)

    return payload



# chat loop starts here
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
        full_response, tool_calls = stream_chat(messages)
        
        # msg = response.choices[0].message

        if not tool_calls:
            messages.append({
                "role" : "assistant",
                "content": full_response
            })
            break

        log(f"Step {steps+1}: model requested {len(tool_calls)} tool calls.")

        messages.append({
            "role" : "assistant",
            "content" : full_response,
            "tool_calls" : build_tool_calls_payload(tool_calls)
        })

        for tool_call in tool_calls:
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