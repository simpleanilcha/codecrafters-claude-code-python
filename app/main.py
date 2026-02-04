import argparse
import os
import sys

from openai import OpenAI
from openai.types.chat.chat_completion_tool_param import ChatCompletionToolParam
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall
from openai.types.shared_params.function_definition import FunctionDefinition
import json

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

def read_tool(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise RuntimeError(f"{file_path} doesn't exist")
    contents = ""
    with open(file_path, "r") as file:
        contents = file.read()  
    return contents

functions_map = {
    "Read": read_tool
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()
    
    read_tool = ChatCompletionToolParam(type="function", function=FunctionDefinition(
        name="Read",
        description="Read and return the contents of a file",
        parameters={
            "type": "object",
            "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
            "required": ["file_path"]
        }
    ))

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[read_tool],
        max_tokens=8000
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    found_tools = False
    for choice in chat.choices:
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            for tool_call in choice.message.tool_calls:
                found_tools = True
                if isinstance(tool_call, ChatCompletionMessageToolCall):
                    fn = functions_map.get(tool_call.function.name, None)
                    if fn:
                        print(fn(**json.loads(tool_call.function.arguments)))
                    else:
                        print("Invalid tool")
    if not found_tools:
        print(chat.choices[0].message.content)


if __name__ == "__main__":
    main()