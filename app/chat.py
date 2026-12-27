"""Chat tab: talk to a local LLM served by Ollama, or to Claude."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import anthropic
import gradio
import httpx
from dotenv import dotenv_values

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

LOCAL = "Local LLM"
CLAUDE = "Claude"

# The first model in each list is the default.
LOCAL_MODELS = ["llama3.2", "qwen2.5:3b", "phi4-mini"]

# (label, model ID) pairs
CLAUDE_MODELS = [
    ("Claude Haiku 5.5", "claude-haiku-5-5"),
    ("Claude Sonnet 5.6", "claude-sonnet-5-6"),
    ("Claude Opus 5.6", "claude-opus-5-6"),
]
CLAUDE_MODEL_IDS = {model_id for _, model_id in CLAUDE_MODELS}

ENV_FILE = Path(__file__).parent.parent / ".env"
PLACEHOLDER_KEY = "your-api-key-here"

ERROR_PREFIX = "⚠️ "

# Loading a model into memory can take a while before the first token arrives.
CHAT_TIMEOUT = httpx.Timeout(300, connect=5)


def update_model_dropdown(provider: str):
    """Show the chosen provider's models, with the first one selected."""
    if provider == CLAUDE:
        _, first_model_id = CLAUDE_MODELS[0]
        return gradio.Dropdown(choices=CLAUDE_MODELS, value=first_model_id)
    return gradio.Dropdown(choices=LOCAL_MODELS, value=LOCAL_MODELS[0])


def message_text(content) -> str:
    """Flatten Gradio's message content (a string or a list of parts) to text."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


def chat(message: str, history: list[dict], model: str) -> Iterator[str]:
    """Stream the model's reply, yielding the text so far.

    Problems are yielded as chat messages rather than raised, because Gradio
    covers the whole conversation with an error overlay when a handler raises.
    """
    if not message.strip():
        yield f"{ERROR_PREFIX}Type a message first."
        return

    messages = [
        {"role": m["role"], "content": message_text(m["content"])} for m in history
    ]
    # Leave out our own error messages, and replies stopped before any text.
    messages = [
        m
        for m in messages
        if m["content"].strip()
        and not (m["role"] == "assistant" and m["content"].startswith(ERROR_PREFIX))
    ]
    messages.append({"role": "user", "content": message})

    if model in CLAUDE_MODEL_IDS:
        yield from chat_claude(messages, model)
    else:
        yield from chat_ollama(messages, model)


def chat_ollama(messages: list[dict], model: str) -> Iterator[str]:
    reply = ""
    try:
        with httpx.stream(
            "POST",
            f"{OLLAMA_URL}/api/chat",
            json={"model": model, "messages": messages},
            timeout=CHAT_TIMEOUT,
        ) as response:
            if response.status_code == 404:
                yield (
                    f"{ERROR_PREFIX}{model} isn't downloaded yet. "
                    f"Run `ollama pull {model}` in a terminal, then try again."
                )
                return
            response.raise_for_status()
            for line in response.iter_lines():
                chunk = json.loads(line)
                if "error" in chunk:
                    yield f"{ERROR_PREFIX}Ollama error: {chunk['error']}"
                    return
                reply += chunk["message"]["content"]
                yield reply
    except httpx.ConnectError:
        yield (
            f"{ERROR_PREFIX}Can't reach Ollama. "
            "Run `ollama serve` in a terminal, then try again."
        )
    except httpx.HTTPError as e:
        yield f"{ERROR_PREFIX}Ollama request failed: {e}"


def claude_api_key() -> str | None:
    """The API key from the environment or .env, or None if it isn't set up.

    Read on every message, so a key added to .env works without a restart.
    """
    key = os.environ.get("ANTHROPIC_API_KEY") or dotenv_values(ENV_FILE).get(
        "ANTHROPIC_API_KEY"
    )
    return None if key == PLACEHOLDER_KEY else key or None


def chat_claude(messages: list[dict], model: str) -> Iterator[str]:
    api_key = claude_api_key()
    if api_key is None:
        yield (
            f"{ERROR_PREFIX}Claude needs an API key. Set `ANTHROPIC_API_KEY` in the "
            "`.env` file in the project folder, then try again."
        )
        return

    options = {}
    if model != "claude-haiku-5-5":  # Haiku has no server-side fallback
        # If a safety classifier declines, retry on the model Anthropic recommends.
        options = {
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }

    reply = ""
    try:
        with anthropic.Anthropic(api_key=api_key) as client:
            with client.beta.messages.stream(
                model=model,
                max_tokens=10000,
                messages=messages,
                output_config={"effort": "medium"},
                **options,
            ) as stream:
                for text in stream.text_stream:
                    reply += text
                    yield reply
                if stream.get_final_message().stop_reason == "refusal":
                    yield f"{ERROR_PREFIX}Claude declined to answer this message."
    except anthropic.AuthenticationError:
        yield f"{ERROR_PREFIX}Claude rejected the API key. Check `ANTHROPIC_API_KEY`."
    except anthropic.RateLimitError:
        yield f"{ERROR_PREFIX}Claude's rate limit was reached. Try again shortly."
    except anthropic.APIStatusError as e:
        yield f"{ERROR_PREFIX}Claude request failed: {e.message}"
    except anthropic.APIConnectionError:
        yield f"{ERROR_PREFIX}Can't reach Claude. Check your internet connection."


with gradio.Blocks() as chat_demo:
    # Reserves the space above the model controls: the chat needs the dropdown to
    # exist first, but should appear before it on the page.
    chat_area = gradio.Column()
    with gradio.Row():
        provider_radio = gradio.Radio(
            label="Chat with",
            choices=[LOCAL, CLAUDE],
            value=LOCAL,
            info="Local LLM runs on your machine. Claude sends the whole "
            "conversation, including earlier local messages, to Anthropic.",
        )
        model_dropdown = gradio.Dropdown(
            label="Model",
            choices=LOCAL_MODELS,
            value=LOCAL_MODELS[0],
        )
    with chat_area:
        gradio.ChatInterface(
            fn=chat,
            additional_inputs=[model_dropdown],
            title="LLM chat",
            flagging_mode="never",
        )
    provider_radio.change(update_model_dropdown, provider_radio, model_dropdown)
