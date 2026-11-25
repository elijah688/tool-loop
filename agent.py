from google import genai
from google.genai import types

import config
import tools


def gemini():
    """The real model, wrapped as a generate(contents, cfg) function."""
    client = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)

    def generate(contents, cfg):
        return client.models.generate_content(model=config.MODEL, contents=contents, config=cfg)

    return generate


class Agent:
    def __init__(self, generate, max_turns: int = config.MAX_TURNS):
        self.generate = generate
        self.max_turns = max_turns
        self.contents: list[types.Content] = []  # the whole chat, resent on every call = memory
        self.cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL),
            tools=[types.Tool(function_declarations=tools.TOOL_SCHEMAS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def run(self, prompt: str) -> str:
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

        # d.1: keep going until the model answers in text, at most max_turns model calls
        for _ in range(self.max_turns):
            response = self.generate(self.contents, self.cfg)

            # c.1: every model turn goes into the history exactly as it came back
            # (Gemini 3 needs it untouched)
            self.contents.append(response.candidates[0].content)

            if not response.function_calls:  # plain answer, we're done
                return response.text

            # c.2: run every tool Gemini asked for, by name
            results = []
            for call in response.function_calls:
                tool = tools.TOOLS.get(call.name)
                if tool is None:  # d.2: a name we don't have; tell the model, don't crash
                    result = {"error": f"unknown tool {call.name!r}"}
                else:
                    try:
                        result = tool(**call.args)
                    except Exception as e:  # d.3: a tool blew up; report it, keep the chat alive
                        result = {"error": f"{type(e).__name__}: {e}"}
                results.append((call.name, result))

            # c.3: send all results back as one message; the loop asks the model again
            parts = [
                types.Part.from_function_response(name=name, response=result)
                for name, result in results
            ]
            self.contents.append(types.Content(role="user", parts=parts))

        return "Stopped: too many tool calls in a row."


def run_agent(prompt: str, generate=None, max_turns: int = config.MAX_TURNS) -> str:
    """What the tests call. No generate given means real Gemini."""
    return Agent(generate or gemini(), max_turns).run(prompt)


def main():
    agent = Agent(gemini())
    while True:
        try:
            prompt = input("you> ")
        except EOFError, KeyboardInterrupt:  # Ctrl+D / Ctrl+C quits cleanly
            print()
            break
        if prompt.strip():
            print("donna>", agent.run(prompt))


if __name__ == "__main__":
    main()
