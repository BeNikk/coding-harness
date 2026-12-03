"""
My Coding Harness - Python starter (Phase 0)
============================================

This file makes ONE call to an LLM and prints the answer. That's all.
Your job over the day is to grow it into a full coding agent.

Run it:
    python main.py

Before running, set three environment variables (or put them in a .env file
in the folder you run from - see .env.example in the repo root):
    LLM_BASE_URL   e.g. https://api.groq.com/openai/v1
    LLM_API_KEY    your key from the provider's website
    LLM_MODEL      a model name from the provider, e.g. openai/gpt-oss-120b

Only the Python standard library is used, so there is nothing to install.
(You may switch to the `requests` or `openai` package later if you prefer -
 but doing it by hand first teaches you what those libraries hide.)
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import platform

TOOLS = [ 
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file, relative to the project folder",
                    }
                },
                "required": ["path"],
            },
        },
    }
]
MAX_STEPS = 20 

def load_dotenv(path):
    """
    Tiny .env loader: reads KEY=VALUE lines into os.environ.

    IMPORTANT: it never overwrites a variable that is already set. The test
    runner sets LLM_BASE_URL etc. to point at a fake server, and your .env
    must not override that.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMError(Exception):
    pass


def call_llm(base_url, api_key, model, messages, tools=None):
    """
    Send a Chat Completions request and return the parsed JSON response.

    The request is a plain HTTP POST:
        URL:     <base_url>/chat/completions
        Headers: Content-Type: application/json
                 Authorization: Bearer <api_key>
        Body:    {"model": "...", "messages": [ {"role": "user", "content": "..."} ]}
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    if tools is not None:
        body["tools"] = tools
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),    # Python dict -> JSON text -> bytes
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            # Some providers block Python's default User-Agent, so send our own.
            "User-Agent": "my-coding-harness/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))   # bytes -> JSON text -> dict
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise LLMError(f"API error {exc.code}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Could not reach the server: {exc.reason}") from exc
    except (OSError, TimeoutError) as exc:
        raise LLMError(f"Could not reach the server: {exc}") from exc

def read_file(path):
    try:
        with open(path, encoding = "utf-8") as file:
            return file.read()
    except OSError as exc:
        return  f"Error reading file {path}: {exc}"

def execute_tool(name, arguments_json):
    try:
        arguments = json.loads(arguments_json)
        if not isinstance(arguments, dict):
            return "Error: tool arguments must be a JSON object"
        if name == "read_file":
            return read_file(**arguments)
        return f"Error: unknown tool {name}"
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return f"Error: invalid arguments for {name}: {exc}"

def build_system_prompt():
    return (
        "You are a coding assistant running in the user's terminal. "
        f"The current working directory is {os.getcwd()}. "
        f"The operating system is {platform.system()}. "
        "Use tools to inspect files instead of guessing. Keep answers concise."
    )

def agent_loop(messages, base_url, api_key, model):
    for _ in range(MAX_STEPS):
        data = call_llm(base_url, api_key, model, messages, tools=TOOLS)
        print(f"Token usage: {data.get('usage', {})}", file=sys.stderr)

        message = data["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            answer = message.get("content") or ""
            messages.append({"role": "assistant", "content": answer})
            return answer

        messages.append({
            "role": message["role"],
            "content": message.get("content"),
            "tool_calls": tool_calls,
        })

        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            arguments_json = tool_call["function"]["arguments"]
            print(f"  -> {name}({arguments_json})", file=sys.stderr)
            result = execute_tool(name, arguments_json)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": str(result),
            })

    return "Stopped: reached the step limit."

def handle_input(line, messages, base_url, api_key, model):
    command = line.strip()

    if command.startswith("/"):
        if command == "/exit":
            return True
        if command == "/clear":
            del messages[1:]
            print("Conversation cleared.")
        elif command == "/help":
            print("Commands: /help, /clear, /exit")
        else:
            print(f"Unknown command: {command}")
        return False

    messages.append({"role": "user", "content": line})
    print(agent_loop(messages, base_url, api_key, model))
    return False

def main(): 
    # Look for .env in the current folder, then in the folder above this file
    # (the repo root), so it is found even when you run the harness elsewhere.
    load_dotenv(".env")
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model:
        print("Error: please set LLM_BASE_URL and LLM_MODEL (see .env.example).", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", dest="prompt")
    args = parser.parse_args()

    # A conversation is just a list of messages. Each has a role and some content.
    messages = [
        {"role": "system", "content": build_system_prompt()}
    ]

    try:
        if args.prompt is not None:
            handle_input(args.prompt, messages, base_url, api_key, model)
            return 0

        while True:
            try:
                line = input("> ")
            except EOFError:
                break

            if not line.strip():
                continue

            if handle_input(line, messages, base_url, api_key, model):
                break

    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
