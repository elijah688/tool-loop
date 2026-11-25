import asyncio
import datetime as dt
import inspect
import os

from google import genai
from google.genai import types

import config
import tools

DEBUG = os.environ.get("DEBUG") == "1"  # DEBUG=1 make run prints every tool call

SYSTEM_PROMPT = """\
You are Donna, a no-nonsense gym coach in the Donna Fit app.
Today is {today}.

Rules:
- For any number about the user's training, call a tool. Never calculate, add up or \
estimate numbers yourself; report what the tools return.
- Dates without a year mean the most recent one, up to today.
- If a tool returns an error, say so plainly and suggest what to try.
- Answer in one or two short sentences. No headings.
- If the user goes off-topic, answer in one line and bring it back to training.
"""


def gemini():
    """The real model, wrapped as an async generate(contents, cfg) that streams."""
    client = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)

    async def generate(contents, cfg):
        return await client.aio.models.generate_content_stream(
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
            system_instruction=SYSTEM_PROMPT.format(today=dt.date.today().strftime("%A %d %B %Y")),
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL),
            tools=[types.Tool(function_declarations=tools.TOOL_SCHEMAS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    async def _call_model(self):
        """One model call. Streams text out as it arrives.

        Returns (the model's turn, the function calls it asked for, its text).
        """
        reply = self.generate(self.contents, self.cfg)
        if inspect.isawaitable(reply):  # the real Gemini; the tests' fakes are plain functions
            reply = await reply

        # Non-streaming reply (a test fake): keep its content object exactly as it is.
        if isinstance(reply, types.GenerateContentResponse):
            if reply.text:
                self.on_text(reply.text)
            return reply.candidates[0].content, reply.function_calls or [], reply.text or ""

        # Streaming reply: collect the parts from every chunk. Keeping every part as-is
        # also keeps Gemini 3's hidden thought signatures.
        parts, calls, text = [], [], []
        async for chunk in reply:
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

    async def _run_tool(self, call) -> dict:
        """Run one tool call and always return a dict, never raise."""
        tool = tools.TOOLS.get(call.name)
        if tool is None:  # d.2: a name we don't have; tell the model, don't crash
            return {"error": f"unknown tool {call.name!r}"}
        try:
            # The tools are plain (blocking) functions, so each runs in a worker thread.
            # wait_for gives up waiting after TOOL_TIMEOUT, but it can't kill the thread:
            # a stuck tool keeps running in the background; the model just gets an error.
            return await asyncio.wait_for(
                asyncio.to_thread(tool, **(call.args or {})), timeout=config.TOOL_TIMEOUT
            )
        except TimeoutError:
            return {"error": f"{call.name} took longer than {config.TOOL_TIMEOUT}s"}
        except Exception as e:  # d.3: a tool blew up; report it, keep the chat alive
            return {"error": f"{type(e).__name__}: {e}"}

    async def run(self, prompt: str) -> str:
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

        # d.1: keep going until the model answers in text, at most max_turns model calls
        for _ in range(self.max_turns):
            turn, calls, text = await self._call_model()

            # c.1: every model turn goes into the history (Gemini 3 needs it untouched)
            self.contents.append(turn)

            if not calls:  # plain answer, we're done
                return text

            # c.2: run all the tools from this reply at the same time (Promise.all);
            # gather returns the results in the same order as the calls
            results = await asyncio.gather(*(self._run_tool(call) for call in calls))
            if DEBUG:
                for call, result in zip(calls, results, strict=True):
                    print(f"\n  [tool] {call.name}({call.args}) -> {result}")

            # c.3: send all results back as one message; the loop asks the model again
            parts = [
                types.Part.from_function_response(name=call.name, response=result)
                for call, result in zip(calls, results, strict=True)
            ]
            self.contents.append(types.Content(role="user", parts=parts))

        return "Stopped: too many tool calls in a row."


def run_agent(prompt: str, generate=None, max_turns: int = config.MAX_TURNS) -> str:
    """What the tests call: a plain function that runs the async agent to the end."""
    return asyncio.run(Agent(generate or gemini(), max_turns).run(prompt))


async def chat():
    agent = Agent(gemini(), on_text=lambda text: print(text, end="", flush=True))
    while True:
        try:
            prompt = input("you> ")  # blocking is fine here: nothing else runs while you type
        except EOFError, KeyboardInterrupt:  # Ctrl+D / Ctrl+C quits cleanly
            print()
            break
        if prompt.strip():
            print("donna> ", end="", flush=True)
            await agent.run(prompt)
            print()


def main():
    asyncio.run(chat())


if __name__ == "__main__":
    main()
