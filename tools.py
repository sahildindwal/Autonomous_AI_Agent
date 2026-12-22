from datetime import datetime
import requests, json
from Utilities.utilities import log

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # raises HTTPError if something goes wrong
    return response.text

def get_city(**arg):
    return "Delhi"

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
                
            }
        },
        "required" : ["city"]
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
    }
]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_city" : get_city,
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