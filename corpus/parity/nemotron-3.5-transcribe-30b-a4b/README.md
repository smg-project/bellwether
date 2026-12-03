# NVIDIA-Nemotron-3.5-Transcribe: the prompt of a transcription request, by the checkpoint's own template

What the chat template of `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` renders for a transcription request,
so that a consumer that builds such a request can check the prompt it renders against a reference. Prompts alone:
no audio is read and no transcript is recorded.

The reference is the prompt the checkpoint's configuration and template describe: one user turn holding the
processor's `default_transcription_prompt`, one space and its `audio_token`, rendered with `enable_thinking=False`
and a generation prompt. The template states this contract itself (the text, one space, one `<|audio|>` per audio
part). The reference reads neither a language nor a caller prompt: the instruction asks for the language as spoken.
The processor class the configuration names is remote code and is not run, so what it would do with a language or
a caller prompt does not show here.

A request built from the same instruction ahead of one audio part, with no system turn and no assistant
continuation, reaches the template in one of three forms, and each row renders all three:

| form | the user turn as the template receives it |
|---|---|
| `parts` | a text part, then an audio part (`{"type": "audio"}`) |
| `string-authored` | one string: the parts in the order the request wrote them, joined by a newline, the audio written as the audio token |
| `string-media-first` | one string: the audio token, a newline, then the text |

## Files

| file | content |
|---|---|
| `record.py` | the recorder (`python -I record.py --chat-template <file> --processor-config <file> --tokenizer-config <file> --checkpoint <id> --revision <commit> --out <dir>`) |
| `transformers-<release>-prompts.jsonl` | a pins line (the checkpoint, its revision, the sha256 of the three files, the instruction, the audio token, the template variables, the library pins), then one line per case: its language and caller prompt, the reference content, prompt and sha256, and per form its content, prompt, sha256 and whether the prompt equals the reference |

## Reading the rows

The five cases (no language, `en`, `de`, a caller prompt, `en` with a caller prompt) render the same prompts: the
request carries the instruction alone in each. `parts` and `string-media-first` equal the reference: the template
joins parts with one space, and moves a leading `<|audio|>\n` behind the text. `string-authored` does not: a string
turn is rendered as it stands, so the text and the token keep the newline between them where the reference has one
space.

The rows are rendered by `chat_template.jinja`. The `chat_template` key of `tokenizer_config.json` is an older form
that renders a turn by `| string` (the pins line records that the two differ); for the three string contents of
these rows, the reference and both string forms, it renders the same prompts.

## What these rows leave out

* The checkpoint's processor class and the token ids: a prompt here is text, before any tokenizer.
* Any turn but one user turn: a system turn, history and tools are not exercised.
