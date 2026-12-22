import os

START_SEQUENCE = "\033[90m"  # ANSI escape code for gray text
END_SEQUENCE = "\033[0m"  # ANSI escape code to end the command given previously

def log(txt):
    if os.getenv("DEBUG") == "True" :
        print(f"\t{START_SEQUENCE}{txt}{END_SEQUENCE}")