# llmprojectv1

A Gradio app, mounted on FastAPI, with two tabs:

- **NER**: finds named entities in your text with spaCy
- **Chat**: talks to a local LLM through [Ollama](https://ollama.com), or to Claude

## Run

```bash
ollama serve            # skip if Ollama is already running
ollama pull llama3.2    # once per model you want to use
uv run fastapi dev app/main.py
```

Then open http://localhost:8000/ui.

## Local models

The dropdown shows the models in `LOCAL_MODELS` in `app/chat.py`. To add one, download it with
`ollama pull <model>` and add its name to that list. Set `OLLAMA_URL` to use an Ollama server at
another address.

## Claude

Copy `.env.example` to `.env` and replace the placeholder with your
[Anthropic API key](https://platform.claude.com/settings/keys). `.env` is ignored by Git.
An `ANTHROPIC_API_KEY` environment variable takes priority over the file.
