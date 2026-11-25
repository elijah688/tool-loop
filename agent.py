import os

from google import genai
from google.genai import types

import config
import tools

DEBUG = os.environ.get("DEBUG") == "1"  # DEBUG=1 make run prints every tool call


def gemini():
    """The real model, wrapped as a generate(contents, cfg) function that streams."""
    client = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)

    def generate(contents, cfg):
        return client.models.generate_content_stream(
            model=config.MODEL, contents=contents, config=cfg
        )

    return generate


class Agent:
    def __init__(self, generate, max_turns: int = config.MAX_TURNS, on_text=None):
        self.generate = generate
        self.max_turns = max_turns
        self.on_text = on_text or (lambda text: None)  # called with each bit of text as it arrives
        self.contents: list[types.Content] = []  # the whole chat, resent on every call = memory
        self.cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL),
            tools=[types.Tool(function_declarations=tools.TOOL_SCHEMAS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def _call_model(self):
        """One model call. Streams text out as it arrives.

        Returns (the model's turn, the function calls it asked for, its text).
        """
        reply = self.generate(self.contents, self.cfg)

        # Non-streaming reply (the tests' fake): keep its content object exactly as it is.
        if isinstance(reply, types.GenerateContentResponse):
            if reply.text:
                self.on_text(reply.text)
            return reply.candidates[0].content, reply.function_calls or [], reply.text or ""

        # Streaming reply: collect the parts from every chunk. Keeping every part as-is
        # also keeps Gemini 3's hidden thought signatures.
        parts, calls, text = [], [], []
        for chunk in reply:
            if not chunk.candidates or not chunk.candidates[0].content:
                continue
            for part in chunk.candidates[0].content.parts or []:
                parts.append(part)
                if part.function_call:
                    calls.append(part.function_call)
                elif part.text and not part.thought:
                    text.append(part.text)
                    self.on_text(part.text)
        return types.Content(role="model", parts=parts), calls, "".join(text)

    def run(self, prompt: str) -> str:
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

        # d.1: keep going until the model answers in text, at most max_turns model calls
        for _ in range(self.max_turns):
            turn, calls, text = self._call_model()

            # c.1: every model turn goes into the history (Gemini 3 needs it untouched)
            self.contents.append(turn)

            if not calls:  # plain answer, we're done
                return text

            # c.2: run every tool Gemini asked for, by name
            results = []
            for call in calls:
                tool = tools.TOOLS.get(call.name)
                if tool is None:  # d.2: a name we don't have; tell the model, don't crash
                    result = {"error": f"unknown tool {call.name!r}"}
                else:
                    try:
                        result = tool(**call.args)
                    except Exception as e:  # d.3: a tool blew up; report it, keep the chat alive
                        result = {"error": f"{type(e).__name__}: {e}"}
                if DEBUG:
                    print(f"\n  [tool] {call.name}({call.args}) -> {result}")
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
    agent = Agent(gemini(), on_text=lambda text: print(text, end="", flush=True))
    while True:
        try:
            prompt = input("you> ")
        except EOFError, KeyboardInterrupt:  # Ctrl+D / Ctrl+C quits cleanly
            print()
            break
        if prompt.strip():
            print("donna> ", end="", flush=True)
            agent.run(prompt)
            print()


if __name__ == "__main__":
    main()
