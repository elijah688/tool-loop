# tool-loop

A tool-calling agent in plain Python on Gemini (Vertex AI), with no agent framework.

It is a small gym coach that answers questions about a training log. The model decides which tool to call. Python does all the maths.

[langchain-agent](https://github.com/elijah688/langchain-agent) is the same agent built with LangChain.

```
you> what's my best squat, and how much did I lift the week of 9 November?
  [tool] get_personal_record({'exercise': 'squat'}) -> {..., 'weight_kg': 110.0, 'reps': 5, 'e1rm_kg': 128.3}
  [tool] get_weekly_volume({'date': '2026-11-09'}) -> {..., 'total_kg': 2775.0}
donna> Your best squat is an estimated one-rep max of 128.3 kg from 9 November 2026, based on 5 reps at 110 kg.
       During the week of 9 November 2026, your total lifted volume was 2,775 kg, consisting of 1,425 kg for squat
       and 1,350 kg for deadlift.
```

## How it works

```mermaid
flowchart TD
    U[User prompt] --> H[Add to history]
    H --> M[Call Gemini with the history and the tool schemas]
    M --> Q{Any tool calls?}
    Q -- no --> A[Stream the answer]
    Q -- yes --> T[Run all the tools at the same time]
    T --> R[Add the results to history]
    R --> C{Turn limit reached?}
    C -- no --> M
    C -- yes --> S[Stop with a message]
```

- **Loop:** `Agent.run` calls the model until it answers in text, for at most 5 model calls.
- **Parallel tools:** `asyncio.gather` runs every tool call of one reply at the same time, each in a worker thread.
- **Errors:** an unknown tool, an exception or a timeout goes back to the model as an error result, so the chat continues.
- **Streaming:** text prints as it arrives. Every part of the reply is kept as it came, because Gemini 3 puts thought signatures in them.
- **Tests:** a fake model drives the loop, so the tests run offline.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| No framework | Every step is visible and easy to test | Streaming, errors and timeouts are my own code |
| The full history goes with each call | Simple memory, no storage | Tokens grow with the chat, and the history is lost on exit |
| Blocking tools in threads | Tools stay plain functions | A timeout stops the wait, but it cannot stop the thread |
| The prompt forbids the model to calculate | Numbers come from tested Python code | Nothing checks the final answer against the tool results |
| `gemini-3.5-flash-lite` with minimal thinking | Fast replies | Less reasoning on hard questions |

## Run it

You need Python 3.14, [uv](https://docs.astral.sh/uv/) and a Google Cloud project with Vertex AI turned on.

```sh
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project

make run     # chat
make debug   # chat, with each tool call printed
make test    # offline tests
make live    # one test against the real model
```

Settings are in `config.py`. You can override each one with an environment variable.
