from langchain_groq import ChatGroq
import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()

# ─── Groq client (with local Ollama fallback if GROQ_API_KEY is unset) ───────
# Valid Groq models: llama-3.3-70b-versatile, llama3-70b-8192, mixtral-8x7b-32768
_GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
client = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=_GROQ_API_KEY
) if _GROQ_API_KEY else None

_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")
_OLLAMA_OPTS = {"temperature": 0.1, "stop": ["\nUser Question:", "\n### Instruction", "\nContext:"]}

_SYSTEM = "You are a regulatory compliance expert."


def _messages(prompt):
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user",   "content": prompt}
    ]


def generate_answer(prompt):
    """Blocking call — returns the full answer as a string."""
    try:
        if client is not None:
            response = client.invoke(_messages(prompt))
            return response.content
        resp = requests.post(
            _OLLAMA_URL,
            json={"model": _OLLAMA_MODEL, "messages": _messages(prompt), "stream": False, "options": _OLLAMA_OPTS},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")
    except Exception as e:
        print("❌ LLM ERROR:", str(e))
        return f"LLM generation failed: {str(e)}"


def stream_answer(prompt):
    """
    Generator — yields text chunks as the LLM produces them.
    Uses LangChain .stream() for real token-by-token streaming.
    """
    messages = _messages(prompt)
    try:
        if client is not None:
            for chunk in client.stream(messages):
                token = chunk.content
                if token:
                    yield token
            return

        with requests.post(
            _OLLAMA_URL,
            json={"model": _OLLAMA_MODEL, "messages": messages, "stream": True, "options": _OLLAMA_OPTS},
            stream=True,
            timeout=120,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
    except Exception as e:
        print("❌ LLM STREAM ERROR:", str(e))
        yield f"LLM generation failed: {str(e)}"