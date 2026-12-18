"""The mistral_common reference oracle for Mistral-native tekken checkpoints.

Checkpoints that ship ``tekken.json`` and no chat template (NemoChonk Flash/Nano and other Mistral-native layouts)
render through ``mistral_common``'s ``MistralTokenizer`` rather than a Jinja template. This module provides all four
recording kinds for such checkpoints under ``--oracle reference``:

- ``MistralCommonOracle`` (``render``): converts an OpenAI-style chat completion request via
  ``ChatCompletionRequest.from_openai`` and encodes it through ``MistralTokenizer`` in ``ValidationMode.test`` (the
  mode vLLM's ``MistralTokenizer`` uses for serving), collapsing each expanded image grid
  (``[IMG]([IMG]|[IMG_BREAK])*[IMG_END]``) back to one ``[IMG]`` placeholder token id so render fixtures record the
  text/template stage before multimodal processor expansion, and returning the prompt token ids and the text decoded
  with ``SpecialTokenPolicy.KEEP``.
- ``MistralTokensOracle`` (``tokenize`` and ``detokenize``): encodes raw text with ``Tekkenizer.encode``
  (``bos=add_special_tokens``, ``eos=False``), reports vocabulary pieces via ``id_to_piece``, and decodes both whole
  and incrementally through ``streaming_decode``.
- ``MistralRoundtripOracle`` (``parse``): appends the stated assistant message to the request's conversation, encodes
  the prompt under ``ValidationMode.test`` and the full conversation under ``ValidationMode.finetuning``, verifies the
  turn extends the prompt token-for-token and preserves every part and argument, cuts at the stop id read from
  ``tekken.json`` (``eos_id``), and records the output token ids and streaming pieces.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
from collections import Counter

from bellwether.inputs import checkpoint_dir

from .reference import Rendered
from .roundtrip import (
    MARKER,
    OutputText,
    argument_entries,
    check_parse_call_arguments,
    declared_types,
    entry_name,
    renamed,
    same_text_candidates,
    strings_of,
    type_not_carried,
    with_argument,
    with_marker_argument,
    without_entry,
)
from .tokens import Detokenized, Tokenized, read_request

SOURCE = "vendor-code:mistral-common"
PARSE_SOURCE = "roundtrip:mistral-common"

# Request fields that mistral_common's ChatCompletionRequest.from_openai reads beyond messages, tools and
# continue_final_message. Top-level request keys override chat_template_kwargs of the same name.
_REQUEST_KWARGS = ("reasoning_effort", "response_format", "tool_choice", "parallel_tool_calls")
# Template-only kwargs injected for HF/Cohere templates that are not mistral_common request fields.
_TEMPLATE_ONLY_KWARGS = frozenset(
    {"add_generation_prompt", "continue_final_message", "cohere_format", "enable_thinking"}
)


def _load_tekken(model: str, revision: str, mode):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    path = checkpoint_dir(model, revision) / "tekken.json"
    if not path.is_file():
        raise FileNotFoundError(f"{model} at {revision} ships no tekken.json")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    mistral = MistralTokenizer.from_file(str(path), mode=mode)
    tekken = mistral.instruct_tokenizer.tokenizer
    if not isinstance(tekken, Tekkenizer):
        raise TypeError(f"{path}: expected Tekkenizer, got {type(tekken).__name__}")
    return path, digest, mistral, tekken


def _request_kwargs(request: dict) -> dict:
    """The kwargs forwarded to ``ChatCompletionRequest.from_openai`` from ``request``: ``chat_template_kwargs`` less
    template-only flags, overlaid with the request's own top-level fields."""
    kwargs = {
        key: value
        for key, value in dict(request.get("chat_template_kwargs") or {}).items()
        if key not in _TEMPLATE_ONLY_KWARGS and key not in ("messages", "tools")
    }
    for key in _REQUEST_KWARGS:
        if key in request:
            kwargs[key] = request[key]
    return kwargs


def _validate_generation_flags(messages: list[dict], continue_final: bool, add_generation_prompt: bool) -> None:
    """Validate ``add_generation_prompt`` and ``continue_final_message`` as vLLM's MistralTokenizer does."""
    if add_generation_prompt and continue_final:
        raise ValueError("cannot set both `add_generation_prompt` and `continue_final_message` to True")
    if not messages:
        raise ValueError("request must contain at least one message")
    last_role = messages[-1].get("role")
    if add_generation_prompt and last_role == "assistant":
        raise ValueError(
            "cannot set `add_generation_prompt` to True when the last message is from the assistant; "
            "use `continue_final_message` instead"
        )
    if continue_final and last_role != "assistant":
        raise ValueError("cannot set `continue_final_message` to True when the last message is not from the assistant")


def streaming_decode(tekken, ids: list[int], *, skip_special_tokens: bool) -> list[str]:
    """Each id's text contribution under an incremental decode of ``tekken`` matching Hugging Face ``DecodeStream``:
    a token ending inside an incomplete UTF-8 character contributes ``""`` and the token completing the character
    carries the whole completed span. Any incomplete bytes left at the end of the sequence are flushed on the final
    token so ``"".join(pieces)`` always equals ``tekken.decode(ids, policy)``."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    policy = SpecialTokenPolicy.IGNORE if skip_special_tokens else SpecialTokenPolicy.KEEP
    pieces: list[str] = []
    prefix = read = 0
    for end in range(1, len(ids) + 1):
        before = tekken.decode(ids[prefix:read], special_token_policy=policy)
        after = tekken.decode(ids[prefix:end], special_token_policy=policy)
        if len(after) > len(before) and not after.endswith("\ufffd"):
            pieces.append(after[len(before) :])
            prefix, read = read, end
        else:
            pieces.append("")
    if read < len(ids) and pieces:
        before = tekken.decode(ids[prefix:read], special_token_policy=policy)
        after = tekken.decode(ids[prefix:], special_token_policy=policy)
        pieces[-1] += after[len(before) :]
    return pieces


def collapse_image_runs(input_ids: list[int], img_id: int, img_break_id: int, img_end_id: int) -> list[int]:
    """Collapse each expanded image grid ``[IMG]([IMG]|[IMG_BREAK])*[IMG_END]`` back to a single ``[IMG]`` token id.

    Render fixtures record the text/template stage (one placeholder per image), matching HF chat templates and the
    DeepSeek prompt encoders; image grid expansion belongs to multimodal processor parity. Operates on token ids from
    ``tekken.json`` so literal ``[IMG]`` / ``[IMG_END]`` text in user messages is untouched."""
    out: list[int] = []
    index, total = 0, len(input_ids)
    while index < total:
        token = input_ids[index]
        if token == img_id:
            cursor = index + 1
            while cursor < total and input_ids[cursor] in (img_id, img_break_id):
                cursor += 1
            if cursor < total and input_ids[cursor] == img_end_id:
                out.append(img_id)
                index = cursor + 1
                continue
        out.append(token)
        index += 1
    return out


def _image_special_ids(tekken) -> tuple[int, int, int] | None:
    """``(img, img_break, img_end)`` token ids from ``tekken.json``, or None when the vocabulary defines none."""
    from mistral_common.tokens.tokenizers.base import SpecialTokens

    tokens = (SpecialTokens.img, SpecialTokens.img_break, SpecialTokens.img_end)
    if not all(tekken.is_special(token) for token in tokens):
        return None
    return tuple(int(tekken.get_special_token(token.value)) for token in tokens)  # type: ignore[return-value]


class MistralCommonOracle:
    source = SOURCE

    def __init__(self, model: str, revision: str) -> None:
        from mistral_common.protocol.instruct.validator import ValidationMode

        self.tekken_path, self.tekken_sha256, self.mistral, self.tekken = _load_tekken(
            model, revision, ValidationMode.test
        )
        self.version = str(self.tekken.version.value)
        self._image_ids = _image_special_ids(self.tekken)

    def render(self, request: dict) -> Rendered:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        messages = request["messages"]
        continue_final = bool(request.get("continue_final_message", False))
        add_generation_prompt = bool(request.get("add_generation_prompt", not continue_final))
        _validate_generation_flags(messages, continue_final, add_generation_prompt)
        mc_request = ChatCompletionRequest.from_openai(
            messages=messages,
            tools=request.get("tools"),
            continue_final_message=continue_final,
            **_request_kwargs(request),
        )
        encoded = self.mistral.encode_chat_completion(mc_request)
        input_ids = [int(i) for i in encoded.tokens]
        if self._image_ids is not None:
            input_ids = collapse_image_runs(input_ids, *self._image_ids)
        text = self.tekken.decode(input_ids, special_token_policy=SpecialTokenPolicy.KEEP)
        return Rendered(input_ids, text, "openai", "system", "mistral-common")

    def provenance(self) -> dict:
        return {
            "oracle": "mistral_common.encode_chat_completion",
            "mistral_common": importlib.metadata.version("mistral-common"),
            "tekken_version": self.version,
            "tekken_sha256": self.tekken_sha256,
            "tokenizer_class": type(self.mistral.instruct_tokenizer).__name__,
            "encoder": f"mistral_common:{type(self.tekken).__name__}",
        }


class MistralTokensOracle:
    source = SOURCE

    def __init__(self, model: str, revision: str) -> None:
        from mistral_common.protocol.instruct.validator import ValidationMode

        self.tekken_path, self.tekken_sha256, self.mistral, self.tekken = _load_tekken(
            model, revision, ValidationMode.test
        )
        self.version = str(self.tekken.version.value)

    def tokenize(self, request: dict) -> Tokenized:
        text, flags = read_request("tokenize", request)
        ids = [int(i) for i in self.tekken.encode(text, bos=flags["add_special_tokens"], eos=False)]
        pieces = [self.tekken.id_to_piece(i) for i in ids]
        return Tokenized(ids, pieces)

    def detokenize(self, request: dict) -> Detokenized:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        text, flags = read_request("detokenize", request)
        ids = [int(i) for i in self.tekken.encode(text, bos=flags["add_special_tokens"], eos=False)]
        skip = flags["skip_special_tokens"]
        policy = SpecialTokenPolicy.IGNORE if skip else SpecialTokenPolicy.KEEP
        whole = self.tekken.decode(ids, special_token_policy=policy)
        pieces = streaming_decode(self.tekken, ids, skip_special_tokens=skip)
        if "".join(pieces) != whole:
            raise ValueError("the tokens do not give back the decoded text under streaming decode")
        return Detokenized(ids, whole, pieces)

    def provenance(self) -> dict:
        return {
            "oracle": f"mistral_common:{type(self.tekken).__name__}",
            "mistral_common": importlib.metadata.version("mistral-common"),
            "tekken_version": self.version,
            "tekken_sha256": self.tekken_sha256,
            "tokenizer_class": type(self.tekken).__name__,
        }


class MistralRoundtripOracle:
    source = PARSE_SOURCE

    def __init__(self, model: str, revision: str) -> None:
        from mistral_common.protocol.instruct.validator import ValidationMode

        self.renderer = MistralCommonOracle(model, revision)
        self.tekken = self.renderer.tekken
        _, _, self.mistral_finetuning, _ = _load_tekken(model, revision, ValidationMode.finetuning)
        eos = self.tekken.eos_id
        if eos is None:
            raise ValueError(f"{model} at {revision}: tekken.json names no eos stop id")
        self.generate_eos_ids = [int(eos)]
        self.generation_config_source = "tekken.json"
        self.stop_ids = set(self.generate_eos_ids)

    def _encode_ids(self, messages: list[dict], tools: list | None, kwargs: dict, *, finetuning: bool) -> list[int]:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        mc_request = ChatCompletionRequest.from_openai(
            messages=messages,
            tools=tools,
            continue_final_message=False,
            **kwargs,
        )
        tokenizer = self.mistral_finetuning if finetuning else self.renderer.mistral
        return [int(i) for i in tokenizer.encode_chat_completion(mc_request).tokens]

    def _as_assistant(self, message: dict) -> dict:
        """Assistant message ready for mistral_common validation: v13+ requires each tool call to carry a non-empty id
        other than 'null' even though the tokenizer never writes ``[CALL_ID]`` into the tokens."""
        assistant = {"role": "assistant", **copy.deepcopy(message)}
        for index, call in enumerate(assistant.get("tool_calls") or []):
            if not call.get("id") or call["id"] == "null":
                call["id"] = f"call_{index}"
        return assistant

    def render_output(self, request: dict, message: dict) -> OutputText:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        if request.get("add_generation_prompt") is False or request.get("continue_final_message"):
            raise ValueError(
                "a parse case's request must end at the generation prompt; `add_generation_prompt: false` and "
                "`continue_final_message` cannot be recorded by the round trip"
            )
        messages = request["messages"]
        tools = request.get("tools")
        kwargs = _request_kwargs(request)
        check_parse_call_arguments(message)
        assistant = self._as_assistant(message)
        self._check_no_stop_id_in_message(assistant)

        prompt_ids = self._encode_ids(messages, tools, kwargs, finetuning=False)
        full_ids = self._encode_ids([*messages, assistant], tools, kwargs, finetuning=True)
        self._check_every_call_is_rendered(messages, tools, kwargs, message, full_ids)
        self._check_every_part_is_rendered(messages, tools, kwargs, message, full_ids)
        self._check_every_part_keeps_its_edges(messages, tools, kwargs, message, full_ids)
        self._check_every_argument_is_rendered(messages, tools, kwargs, message, full_ids)
        self._check_every_argument_keeps_its_type(messages, tools, kwargs, message, full_ids)

        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "mistral_common does not extend the generation prompt when the turn is appended; "
                "the round trip is lossy for this case"
            )
        turn_ids = full_ids[len(prompt_ids) :]
        stop_index = next((idx for idx, token in enumerate(turn_ids) if token in self.stop_ids), None)
        if stop_index is None:
            raise ValueError("no stop id closes the rendered assistant turn")
        stop_id = turn_ids[stop_index]
        after_ids = [token for token in turn_ids[stop_index + 1 :] if token not in self.stop_ids]
        after_text = self.tekken.decode(after_ids, special_token_policy=SpecialTokenPolicy.KEEP)
        if after_text.strip():
            name = self.tekken.id_to_piece(stop_id)
            raise ValueError(f"the turn goes on after stop id {stop_id} ({name!r}): {after_text[:80]!r}")

        output_ids = turn_ids[:stop_index]
        text = self.tekken.decode(output_ids, special_token_policy=SpecialTokenPolicy.KEEP)
        output_pieces = streaming_decode(self.tekken, output_ids, skip_special_tokens=False)
        if "".join(output_pieces) != text:
            raise ValueError("the output's tokens do not give back its text under streaming decode")
        finish_reason = "tool_calls" if message.get("tool_calls") else "stop"
        end_of_turn = {"stop_id": stop_id, "found_by": "turn"}
        return OutputText(
            text=text,
            output_ids=output_ids,
            output_pieces=output_pieces,
            finish_reason=finish_reason,
            end_of_turn=end_of_turn,
            ids_without_unicode_normalization=False,
            content_format="openai",
            developer_role="system",
            template_source="mistral-common",
            tool_call_ids=None,
        )

    def _check_no_stop_id_in_message(self, assistant: dict) -> None:
        for where, text in strings_of(assistant):
            for token in self.tekken.encode(text, bos=False, eos=False):
                if token in self.stop_ids:
                    name = self.tekken.id_to_piece(token)
                    raise ValueError(
                        f"the message's own text holds stop id {token} ({name!r}) in {where}: generation stops there"
                    )

    def _check_every_call_is_rendered(
        self, messages: list[dict], tools: list | None, kwargs: dict, message: dict, full_ids: list[int]
    ) -> None:
        for index, call in enumerate(message.get("tool_calls") or []):
            for change, what in ((renamed, "renaming"), (with_marker_argument, "adding an argument to")):
                variant = self._as_assistant(change(message, index))
                try:
                    again = self._encode_ids([*messages, variant], tools, kwargs, finetuning=True)
                except Exception:
                    continue
                if again == full_ids:
                    raise ValueError(
                        f"mistral_common does not render every tool call: {what} call {index} "
                        f"({call['function']['name']}) leaves the rendered turn unchanged"
                    )

    def _check_every_part_is_rendered(
        self, messages: list[dict], tools: list | None, kwargs: dict, message: dict, full_ids: list[int]
    ) -> None:
        for part, what in (("reasoning_content", "reasoning"), ("content", "content")):
            text = message.get(part)
            if not isinstance(text, str) or not text:
                continue
            variant = self._as_assistant({**message, part: text + MARKER})
            try:
                again = self._encode_ids([*messages, variant], tools, kwargs, finetuning=True)
            except Exception:
                continue
            if again == full_ids:
                raise ValueError(
                    f"mistral_common does not render the message's {what}: changing {part} leaves the turn unchanged"
                )

    def _check_every_part_keeps_its_edges(
        self, messages: list[dict], tools: list | None, kwargs: dict, message: dict, full_ids: list[int]
    ) -> None:
        for part, what in (("reasoning_content", "reasoning"), ("content", "content")):
            text = message.get(part)
            if not isinstance(text, str) or not text:
                continue
            for edge, char, rest in (("first", text[0], text[1:]), ("last", text[-1], text[:-1])):
                if not char.isspace():
                    continue
                variant = self._as_assistant({**message, part: rest})
                try:
                    again = self._encode_ids([*messages, variant], tools, kwargs, finetuning=True)
                except Exception:
                    continue
                if again == full_ids:
                    raise ValueError(
                        f"mistral_common trims the message's {what}: removing its {edge} character {char!r} "
                        "leaves the rendered turn unchanged"
                    )

    def _check_every_argument_is_rendered(
        self, messages: list[dict], tools: list | None, kwargs: dict, message: dict, full_ids: list[int]
    ) -> None:
        for index, call in enumerate(message.get("tool_calls") or []):
            arguments = json.loads(call["function"]["arguments"])
            for path, value in argument_entries(arguments):
                variant = self._as_assistant(without_entry(message, index, path))
                try:
                    again = self._encode_ids([*messages, variant], tools, kwargs, finetuning=True)
                except Exception:
                    continue
                if again == full_ids:
                    null = ", whose value is null" if value is None else ""
                    raise ValueError(
                        f"mistral_common writes nothing for argument {entry_name(path)} of call {index} "
                        f"({call['function']['name']}){null}"
                    )

    def _check_every_argument_keeps_its_type(
        self, messages: list[dict], tools: list | None, kwargs: dict, message: dict, full_ids: list[int]
    ) -> None:
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call["function"]["name"]
            for name, value in json.loads(call["function"]["arguments"]).items():
                types = declared_types(tools, function, name)
                for candidate in same_text_candidates(value, types):
                    variant = self._as_assistant(with_argument(message, index, name, candidate))
                    try:
                        again = self._encode_ids([*messages, variant], tools, kwargs, finetuning=True)
                    except Exception:
                        continue
                    if again == full_ids:
                        raise ValueError(type_not_carried(function, name, value, candidate, types))

    def provenance(self) -> dict:
        return self.renderer.provenance()

    def generate_stop(self) -> dict:
        return {"generate_stop_ids": self.generate_eos_ids, "generate_stop_ids_from": self.generation_config_source}

    def stop_sets_differ(self, model: str, recorded: list[int]) -> str | None:
        outside = Counter(stop_id for stop_id in recorded if stop_id not in self.generate_eos_ids)
        if not outside:
            return None
        named = ", ".join(f"{i} ({self.tekken.id_to_piece(i)!r})" for i in sorted(outside))
        return (
            f"stop sets differ for {model}: {self.generation_config_source} stops on {self.generate_eos_ids}, "
            f"so {outside.total()} of the {len(recorded)} outputs recorded here end on another stop id: {named}"
        )
