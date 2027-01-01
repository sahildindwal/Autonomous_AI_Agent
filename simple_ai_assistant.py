#standart library imports
import os

# Third-party imports
from openai import OpenAI, APIError, APIConnectionError, RateLimitError
from dotenv import load_dotenv
from types import SimpleNamespace

# Local modules
from tools import TOOLS, run_tool
from Utilities.utilities import log
from memory import list_chats, load_chat, save_chat

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

# Safety limit: the max number of model rounds for ONE user question
MAX_STEPS = 10

SYSTEM_MESSAGE = {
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

messages = [SYSTEM_MESSAGE]
chat_file_path = None  # None means a new chat that is not saved yet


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

# Print the saved chats as a numbered list
def show_chats(chats):
    chat_number = 1
    for chat in chats:
        title = chat["title"]
        count = chat["count"]
        updated = chat["updated"]

        print(f"{chat_number}. {title} - {count} messages (Last updated: {updated})")
        chat_number += 1

# Before starting the chat, offer the user to resume the last message/chat
existing_chats = list_chats()

if existing_chats:
    last_chat = existing_chats[0]
    answer = input(f"Continue your last chat \"{last_chat["title"]}\"? (y/n): ")

    if answer=="y":
        data = load_chat(last_chat["path"])
        if data is not None:
            messages = [SYSTEM_MESSAGE] + data["messages"]
            chat_file_path = last_chat["path"]
            print(f"Resumed: {last_chat['title']} ({len(data['messages'])} messages)")

# chat loop starts here
while True:
    user_input = input("\nYOU: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    # Now, user can also give commands like /new, /chats, /resume, /NEW, /CHATS, /RESUME

    command = user_input.strip().lower()

    if command=="/new":
        messages = [SYSTEM_MESSAGE]
        chat_file_path = None
        print("Started a new chat. The old one is still saved.")
        continue

    if command=="/chats":
        chats = list_chats()
        if chats:
            show_chats(chats)
        else:
            print("No saved chats yet.")
        continue

    if command=="/resume":
        chats = list_chats()
        if not chats:
            print("No chats to resume.")
            continue

        show_chats(chats)
        choice = input("Input Chat number to resume (Press Enter to cancel): ")
        choice.strip()

        if not choice:
            continue

        if not choice.isdigit() or not (1<=int(choice)<=len(chats)):
            print("Invalid Choice. Command Cancelled...")
            continue

        picked_chat = chats[int(choice)-1]
        data = load_chat(picked_chat["path"])
        if data in None:
            print("That chat could not be loaded.")
            continue

        messages = [SYSTEM_MESSAGE] + data["messages"]
        chat_file_path = picked_chat["path"]
        print(f"Resumed: {picked_chat['title']} ({len(data['messages'])} messages)")
        continue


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
        chat_file_path = save_chat(chat_file_path, messages[1:])
        continue

    messages.append({
        "role": "assistant",
        "content": full_response
    })
    chat_file_path = save_chat(chat_file_path, messages[1:])