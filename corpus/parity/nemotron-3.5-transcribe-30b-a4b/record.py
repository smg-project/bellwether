"""The prompt rows of a transcription request for NVIDIA-Nemotron-3.5-Transcribe: the reference prompt and the
forms a server may hand the checkpoint's chat template, each rendered by that template.

``python -I record.py --chat-template <chat_template.jinja> --processor-config <processor_config.json>
--tokenizer-config <tokenizer_config.json> --checkpoint <id> --revision <commit> --out <dir>`` writes
``transformers-<release>-prompts.jsonl`` under ``<dir>``: a pins line first, then one line per case.

The reference is the prompt the checkpoint's configuration and template describe for a transcription: one user turn
holding the processor's ``default_transcription_prompt``, one space and its ``audio_token``, rendered with
``enable_thinking=False`` and a generation prompt. It reads neither a language nor a caller prompt. The processor
class the configuration names is remote code; it is not run.

The request a server builds holds the same instruction as a text part ahead of one audio part, no system turn and
no assistant continuation, whatever the language and the caller prompt. It reaches the template in one of three
forms: as content parts (the text, then the audio); as one string with the parts joined by a newline in the order
the request wrote them, the audio written as the audio token; or as one string with the audio token first, a
newline, then the text. Each row renders all three and says which equal the reference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import jinja2
import transformers
from transformers.utils.chat_template_utils import render_jinja_template

CALLER_PROMPT = "Names: Ada Lovelace, Grace Hopper."
CASES = [
    ("no-language", None, None),
    ("language-en", "en", None),
    ("language-de", "de", None),
    ("caller-prompt", None, CALLER_PROMPT),
    ("language-en-caller-prompt", "en", CALLER_PROMPT),
]
SPECIAL_TOKENS = ("bos_token", "eos_token", "pad_token", "unk_token")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render(template: str, content, variables: dict) -> str:
    rendered = render_jinja_template(
        conversations=[[{"role": "user", "content": content}]],
        chat_template=template,
        add_generation_prompt=True,
        **variables,
    )
    while not isinstance(rendered, str):
        rendered = rendered[0]
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    template_bytes = args.chat_template.read_bytes()
    processor_bytes = args.processor_config.read_bytes()
    tokenizer_bytes = args.tokenizer_config.read_bytes()
    template = template_bytes.decode()
    processor = json.loads(processor_bytes)
    tokenizer = json.loads(tokenizer_bytes)
    instruction = processor["default_transcription_prompt"]
    audio = processor["audio_token"]
    variables = {name: tokenizer[name] for name in SPECIAL_TOKENS if isinstance(tokenizer.get(name), str)}
    variables["enable_thinking"] = False

    reference_content = f"{instruction} {audio}"
    reference = render(template, reference_content, variables)
    forms = {
        "parts": [{"type": "text", "text": instruction}, {"type": "audio"}],
        "string-authored": f"{instruction}\n{audio}",
        "string-media-first": f"{audio}\n{instruction}",
    }
    rendered = {name: render(template, content, variables) for name, content in forms.items()}

    pins = {
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "chat_template_sha256": sha256(template_bytes),
        "processor_config_sha256": sha256(processor_bytes),
        "tokenizer_config_sha256": sha256(tokenizer_bytes),
        "tokenizer_config_template_equal": tokenizer.get("chat_template") == template,
        "instruction": instruction,
        "audio_token": audio,
        "variables": variables,
        "add_generation_prompt": True,
        "transformers": transformers.__version__,
        "jinja2": jinja2.__version__,
    }
    lines = [json.dumps({"pins": pins}, ensure_ascii=False)]
    for case, language, prompt in CASES:
        row = {
            "case": case,
            "language": language,
            "prompt": prompt,
            "reference": {
                "content": reference_content,
                "prompt": reference,
                "sha256": sha256(reference.encode()),
            },
        }
        for name, content in forms.items():
            text = rendered[name]
            row[name] = {
                "content": content,
                "prompt": text,
                "sha256": sha256(text.encode()),
                "equal": text == reference,
            }
        lines.append(json.dumps(row, ensure_ascii=False))

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"transformers-{transformers.__version__}-prompts.jsonl"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
