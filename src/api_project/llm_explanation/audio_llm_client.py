import base64
import json
import urllib.request
from pathlib import Path


DEFAULT_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "lfm3-audio"
SYSTEM_PROMPT = (
    "Answer questions about the provided audio clip. "
    "Respond in text. Base acoustic claims only on what is audible."
)


def describe_audio(
    audio_path: str | Path,
    prompt: str,
    url: str = DEFAULT_URL,
) -> str:
    encoded = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")

    payload = {
        "model": DEFAULT_MODEL,
        "stream": False,
        "temperature": 0,
        "max_tokens": 350,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": encoded,
                            "format": "wav",
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            },
        ],
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.load(response)

    description = result["choices"][0]["message"]["content"]

    if not description:
        raise RuntimeError("Audio LLM returned an empty response")

    return description.strip()