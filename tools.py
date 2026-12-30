from datetime import datetime
import os
import requests, json
from Utilities.utilities import log
from rag import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # raises HTTPError if something goes wrong
    return response.text

def get_city(**arg):
    return "Delhi"

def search_kb(query):
        log(f"🔍 Searching for '{query}' in knowledge base...")
        
        results = search(query, top_k=3)
        
        for r in results:
            log(f"{r['score']:.2f} - {r['source']} #{r['chunk_id']} - {r['size']} characters")

        blocks = []
        for r in results:
             sourcefileName = r['source']
             chunk_id = r['chunk_id']
             chunk_text = r['text']

             header = f"{sourcefileName} #{chunk_id}"
             block = f"{header}\n{chunk_text}"
             blocks.append(block)

        return "\n\n".join(blocks)

#TOOLS = [{}, {}, {}]
TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns current data and time as a formatted string.",
            "parameters" : {
                "type" : "object",
                "properties" : {},
                "additionalProperties" : False        # This tells the model not to generate unnecessary arguments.
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Takes city as input and returns current weather of that particular city.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "City name to get weather for."
                    }
                },
                "required" : ["city"]
                
            }
        },
        
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city",
            "description" : "Returns the city of user where user is currently present in. If user asks about its current location, or metnions 'my location' use this to get the user's location"
        },
        "parameters" : {
            "type":"object",
            "properties" : {},
            "additionalProperties" : False
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "search_kb",
            "description" : "Searches the knowledge base for relevant information about Zorvex Technologies company based on the user's query. If the user asks for information that is not available to you, use this tool to search the knowledge base and provide relevant information about leave, medical, HR, hiring, tech, travel expenses, rca and other relavent topics about the company."
            "It is a valuable resource for users seeking information about the organization."
            "Returns the most relevant passages with their source and similarity score. If no relevant information is found, return an empty list.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The user's query to search in the knowledge base. This should be a clear and concise question or statement that describes the information the user is seeking."
                    }
                },
                "required" : ["query"]
            }
        }
    }
]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_city" : get_city,
    "search_kb" : search_kb
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_arg = {}

    try:
        func_arg = json.loads(tool_call.function.arguments or "{}")  #jsonloads convert string to json
        log(f"🔧{func_name}({func_arg})")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = fn(**func_arg)  # ** converts it into dictionary
    except Exception as e:
        result = f"Error while running {func_name} : {e}"

    log(f"  ↳ {result}")
    return str(result)