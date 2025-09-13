import os
from openai import OpenAI
from openai.types.chat import ChatCompletionFunctionToolParam
from ddgs import DDGS
import json
from pprint import pprint

# Define your tool schema
DDGS_TOOL: ChatCompletionFunctionToolParam = {
    "type": "function",
    "function": {
        "name": "ddgs_search",
        "description": "Perform a DuckDuckGo search and return results as a list of dicts.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query for DuckDuckGo."},
                "max_results": {"type": "integer", "description": "Maximum number of results to return.", "default": 10}
            },
            "required": ["query"]
        }
    }
}

# Local implementation of the tool
def ddgs_search(query: str, max_results: int = 10):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title"),
                "href": r.get("href"),
                "body": r.get("body")
            })
    return results

client = OpenAI(
    api_key=os.environ.get("LLAMA_API_KEY"),
    base_url="https://api.llama.com/compat/v1/",
)

def run_tool_call_flow(user_prompt: str):
    # Step 1: Initial completion with tool call
    response = client.chat.completions.create(
        model="Llama-4-Maverick-17B-128E-Instruct-FP8",
        messages=[{"role": "user", "content": user_prompt}],
        tools=[DDGS_TOOL],
        tool_choice="auto"
    )

    choice = response.choices[0]
    message = getattr(choice, "message", None)
    if not (message and hasattr(message, "tool_calls") and message.tool_calls):
        print("No tool_calls found in the response.")
        return

    for tool_call in message.tool_calls:
        if (
            hasattr(tool_call, "function")
            and hasattr(tool_call.function, "name")
            and tool_call.function.name == "ddgs_search"
        ):
            print("ddgs_search tool call output (function call):")
            pprint(tool_call)

            # Step 2: Execute the tool locally
            args = json.loads(tool_call.function.arguments)
            query = args.get("query")
            max_results = args.get("max_results", 10)
            search_results = ddgs_search(query, max_results)
            print("\nActual ddgs_search results:")
            pprint(search_results)

            # Step 3: Prepare tool message and new messages list
            tool_message = {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(search_results)
            }
            new_messages = [
                {"role": "user", "content": user_prompt},
                message.model_dump() if hasattr(message, "model_dump") else message.__dict__,
                tool_message
            ]

            # Step 4: Second completion with tool output
            followup_response = client.chat.completions.create(
                model="Llama-4-Maverick-17B-128E-Instruct-FP8",
                messages=new_messages,
                tools=[DDGS_TOOL],
                tool_choice="auto"
            )
            print("\nAssistant's final response after tool execution:")
            if hasattr(followup_response, "choices") and followup_response.choices:
                pprint(followup_response.choices[0].message.content)
            else:
                print("No assistant response after tool execution.")

# Usage example
if __name__ == "__main__":
    run_tool_call_flow("Search DuckDuckGo for the latest news about AI.")
