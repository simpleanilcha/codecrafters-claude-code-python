import argparse
import os
import sys
import subprocess

from typing import Iterable, cast, Callable
from openai import OpenAI
from openai.types.chat.chat_completion_tool_param import ChatCompletionToolParam
from openai.types.chat.chat_completion_tool_message_param import ChatCompletionToolMessageParam
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from openai.types.chat.chat_completion_message_function_tool_call_param import (
    ChatCompletionMessageFunctionToolCallParam, Function
)
from openai.types.chat.chat_completion_user_message_param import (
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_assistant_message_param import (
    ChatCompletionAssistantMessageParam,
)
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)
from openai.types.shared_params.function_definition import FunctionDefinition
import json

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# Tool Definitions


def read_tool(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise RuntimeError(f"{file_path} doesn't exist")
    contents = ""
    with open(file_path, "r") as file:
        contents = file.read()
    return contents

def write_tool(file_path: str, content: str) -> str:
    with open(file_path, "w") as file:
        file.write(content)
    return f"Written to {file_path}"

def bash_tool(command: str) -> str:
    output_bytes = subprocess.check_output([command], shell=True)
    output_string = output_bytes.decode("utf-8")
    return output_string

functions_map: dict[str, Callable[..., str]] = {"Read": read_tool, "Write": write_tool, "Bash": bash_tool}


# Utility functions


def get_chat_completion_choice(
    client: OpenAI,
    history: Iterable[ChatCompletionMessageParam],
    tools: list[ChatCompletionToolParam],
    model_id: str = "anthropic/claude-haiku-4.5",
):
    chat = client.chat.completions.create(
        model=model_id,
        messages=history,
        tools=tools,
        max_tokens=1000,
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    return chat.choices[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    read_tool = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="Read",
            description="Read and return the contents of a file",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        ),
    )
    
    write_tool = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="Write",
            description="Write content to a file",
            parameters={
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {    
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                }
            }
        )
    )

    bash_tool = ChatCompletionToolParam(
        type="function",
        function=FunctionDefinition(
            name="Bash",
            description="Execute a shell command",
            parameters={
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                }
            }
        )
    )

    history: Iterable[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", ChatCompletionUserMessageParam(role="user", content=args.p))
    ]

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    tools = [read_tool, write_tool, bash_tool]

    reason = "continue"
    final_message = ""
    while reason != "stop":
        choice = get_chat_completion_choice(client, history, tools)
        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            for tool_call in choice.message.tool_calls:
                if isinstance(tool_call, ChatCompletionMessageToolCall):
                    assistant_message = ChatCompletionAssistantMessageParam(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageFunctionToolCallParam(
                                id=tool_call.id,
                                function=Function(
                                    name=tool_call.function.name,
                                    arguments=tool_call.function.arguments
                                ),
                                type="function",
                            )
                        ],
                    )

                    history.append(cast("ChatCompletionMessageParam", assistant_message))
                    fn = functions_map.get(tool_call.function.name, None)
                    if fn:
                        try:
                            fn_result = fn(**json.loads(tool_call.function.arguments))
                            tool_message = ChatCompletionToolMessageParam(
                                tool_call_id=tool_call.id,
                                role="tool",
                                content=fn_result
                            )
                            history.append(cast("ChatCompletionMessageParam", tool_message))
                        except Exception as e:
                            print(e)
                            reason = "stop"
                    else:
                        print("Invalid tool")

        if choice.finish_reason == "stop":
            reason = "stop"
            final_message = choice.message.content

    print(history, file=sys.stderr)
    print(final_message)


if __name__ == "__main__":
    main()