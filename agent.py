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
    def __init__(self, generate, max_turns: int = 5):
        self.generate = generate
        self.max_turns = max_turns

    def run(self, prompt: str) -> str:
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL),
            tools=[types.Tool(function_declarations=tools.TOOL_SCHEMAS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        # Your part: steps a to e from BRIEF.md go here.
        response = self.generate(contents, cfg)
        return response.text


def run_agent(prompt: str, generate=None, max_turns: int = 5) -> str:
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
