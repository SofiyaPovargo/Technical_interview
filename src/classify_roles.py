from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

INPUT_DIR = Path("data/interim/speaker_turns")
OUTPUT_DIR = Path("data/interim/role_predictions")

MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-v4-flash")
BASE_URL = os.getenv("LLM_BASE_URL", "https://opencode.ai/zen/go/v1")
API_KEY = os.getenv("OPENCODE_GO_API_KEY", "")


def load_go_api_key() -> str:
    if API_KEY:
        return API_KEY

    auth_path = Path.home() / ".local/share/opencode/auth.json"

    if not auth_path.exists():
        raise ValueError(
            "API key not found. Set OPENCODE_GO_API_KEY or run '/connect' in opencode."
        )

    auth = json.loads(auth_path.read_text(encoding="utf-8"))

    return auth["opencode-go"]["key"]


client = OpenAI(
    base_url=BASE_URL,
    api_key=load_go_api_key(),
    default_headers={
        "x-opencode-session": os.getenv("OPENCODE_SESSION_ID", str(uuid.uuid4())),
    },
)


SYSTEM_PROMPT = """
You analyze transcripts of mock technical job interviews.

Speakers were detected from the audio by a diarization model.
Classify every distinct speaker using exactly one label:
- interviewer: asks questions, introduces interview sections, explains tasks,
  evaluates or directs the interview;
- candidate: answers questions, describes experience, explains technical decisions,
  asks clarification questions;
- other: greetings, advertisements, narrator, sponsor message, unrelated speech,
  unclear fragment.

Use the content spoken by each speaker and the dialogue context.
Do not infer personal traits.
Return ONLY valid JSON with this exact schema:

{
  "speakers": [
    {
      "speaker": "SPEAKER_00",
      "role": "interviewer",
      "confidence": 0.0,
      "reason": "short explanation"
    }
  ]
}
""".strip()


def extract_json(text: str) -> dict:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if match is None:
        raise ValueError(f"Model did not return JSON: {text[:500]}")

    return json.loads(match.group(0))


def group_texts_by_speaker(utterances: list[dict]) -> list[dict]:
    grouped: dict[str, list[str]] = {}

    for utterance in utterances:
        grouped.setdefault(utterance["speaker"], []).append(utterance["text"])

    return [
        {
            "speaker": speaker,
            "text": " ".join(texts),
        }
        for speaker, texts in grouped.items()
    ]


def classify_speakers(speakers: list[dict]) -> dict[str, dict]:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Classify the role of each speaker from one interview.\n"
                    "Use the content spoken by every speaker.\n\n"
                    f"{json.dumps({'speakers': speakers}, ensure_ascii=False)}"
                ),
            },
        ],
    )

    content = response.choices[0].message.content

    if content is None:
        raise ValueError("Model returned empty content.")

    result = extract_json(content)

    if "speakers" not in result:
        raise ValueError("Missing 'speakers' field in model response.")

    predictions: dict[str, dict] = {}

    for item in result["speakers"]:
        predictions[item["speaker"]] = {
            "role": item["role"],
            "role_confidence": float(item["confidence"]),
            "role_reason": item["reason"],
        }

    return predictions


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(INPUT_DIR.glob("*.json"))

    for input_path in tqdm(input_files, desc="Classifying speaker roles"):
        output_path = OUTPUT_DIR / input_path.name

        if output_path.exists():
            continue

        source = json.loads(input_path.read_text(encoding="utf-8"))
        utterances = source["utterances"]
        speakers = group_texts_by_speaker(utterances)
        predictions = classify_speakers(speakers)

        labeled_utterances = []

        for utterance in utterances:
            prediction = predictions.get(utterance["speaker"])

            if prediction is None:
                prediction = {
                    "role": "other",
                    "role_confidence": 0.0,
                    "role_reason": "No prediction returned by the model.",
                }

            labeled_utterances.append({**utterance, **prediction})

        result = {
            "video_id": source["video_id"],
            "language_code": source["language_code"],
            "language": source["language"],
            "is_generated": source["is_generated"],
            "utterances": labeled_utterances,
        }

        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
