from config import DEBUG

START_SEQUENCE = "\033[90m" #ANSI escape code for gray text
END_SEQUENCE = "\033[0m" #ANSI escape code to reset text color

def log(text):
    if DEBUG:
        print(f"{START_SEQUENCE}{text}{END_SEQUENCE}")