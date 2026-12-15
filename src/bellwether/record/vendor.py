"""The vendor-code oracle: a checkpoint whose tokenizer or prompt format is the vendor's own code, run in a sandbox.

A checkpoint may ship a prompt encoder in place of a chat template: a module under ``encoding/`` whose
``encode_messages`` renders the chat format (DeepSeek V3.2's ``encoding_dsv32.py``, V4's ``encoding_dsv4.py``). The
engine's server renders such a checkpoint with its own copy of the module through a tokenizer mode picked by the
architecture (``ENCODER_RENDERERS``), never with a template and never with the checkpoint's module; it picks the mode
by architecture alone, so a checkpoint of such an architecture renders through the engine's copy whatever it ships, a
template included (DeepSeek-V3.2-Exp ships a template and no module). The vendor-code oracle runs the engine's copy
(``prompt_encoder``: pinned by commit and sha256 in ``engine_encoders.toml``, staged into the sandbox by ``bellwether
sandbox-record`` under ``ENGINE_DIR_ENV`` and checked against the pin before it is imported), inside the sandbox only,
and calls it as the engine's mode does (``ENCODER_RULES``, one rule per mode, each stating what the engine's wrapper
does at the release ``engine_encoders.toml`` pins, v0.35.0), on the messages as the engine's renderer hands them to the
mode (``as_the_renderer_hands_them`` for V3.2 and V4: ``parse_chat_messages`` in the mode's content format, an
assistant's ``reasoning`` under both of the engine's keys, then ``_postprocess_messages``; the V4.1 mode reads the
request's messages itself). The V3.2 and V4 modes tokenize the text with the checkpoint's tokenizer and no special
tokens added; the V4.1 mode gives its own ids, in which an added token a client spells is the text it spells
(``SpelledTokens``). A module the checkpoint ships stays an oracle input: a revision that changes it is one to read
again against the engine's copy.

Some checkpoints render or tokenize through code from their own repository: a tokenizer class that
``tokenizer_config.json`` names in ``auto_map``, such as Kimi-K3's tiktoken tokenizer, which renders its chat format
itself. bellwether runs that code only inside the sandbox ``bellwether sandbox-record`` starts. The sandbox is a
network-less container holding bellwether, the checkpoint's snapshot (checked against its manifest, every Python file
included) and the corpus, and nothing that can reach the Hugging Face token (docs/benchmark-sets.md, "Running vendor
code"). The image marks itself with ``SANDBOX_ENV``; anywhere else the oracle refuses before any vendor code is
imported.

A vendor tokenizer may have no fast ``tokenizers`` backend, so the round trip's output pieces come from an incremental
decode through the tokenizer's own ``decode`` (``incremental_pieces``), as vLLM's detokenizer reads a slow tokenizer.

The engine's server renders some vendor-code checkpoints with a renderer of its own, which rewrites the request's kwargs
before it calls the class: a Kimi K3 checkpoint (``KimiK3ForConditionalGeneration``) gets vLLM's Kimi K3 renderer
(``vllm/config/model.py:702-719`` picks the tokenizer mode ``kimi_k3`` for the architecture, ``vllm/renderers/
registry.py`` maps it to ``KimiK3Renderer``, at v0.31.0), whose ``_apply_k3_thinking_kwargs`` (``vllm/renderers/
kimi_k3.py:48-66``) turns the engine's ``enable_thinking`` alias into the class's ``thinking``, a ``reasoning_effort``
into ``thinking_effort`` (``none`` switches thinking off) and refuses an effort the class does not know, as the server
refuses the request. The oracle hands the class the kwargs as that renderer hands them (``kimi_k3_kwargs``), so the
reference is the engine's prompt and not the bare call's; the provenance names the renderer (``engine_renderer``).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import json
import os
import re
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path

from bellwether.inputs import ENCODER_MODES, checkpoint_dir, vendor_encoder

SANDBOX_ENV = "BELLWETHER_SANDBOX"  # "1" inside the sandbox image only
IMAGE_ENV = "BELLWETHER_SANDBOX_IMAGE"  # the image the sandbox runs, for the provenance
ENGINE_DIR_ENV = "BELLWETHER_ENGINE_DIR"  # where the sandbox holds the engine's staged files (its encoder copies)
ENGINE_ENCODERS = Path(__file__).with_name("engine_encoders.toml")  # the engine's encoder copies, pinned
SOURCE = "vendor-code"


class OutsideTheSandbox(RuntimeError):
    """The vendor-code oracle was asked for outside the sandbox."""


def require_sandbox(model: str) -> None:
    """Refuse unless this process runs inside the sandbox image, before anything of the vendor's is read."""
    if os.environ.get(SANDBOX_ENV) != "1":
        raise OutsideTheSandbox(
            f"{model}: the vendor-code oracle runs the vendor's code only inside the sandbox; record the checkpoint "
            "with `bellwether sandbox-record`, which checks its files against the manifest and starts the sandbox"
        )


# The architecture the engine's server renders with its Kimi K3 renderer, and the efforts that renderer admits
# (``_K3_THINKING_EFFORTS`` in ``vllm/renderers/kimi_k3.py`` at v0.31.0).
KIMI_K3_ARCHITECTURE = "KimiK3ForConditionalGeneration"
KIMI_K3_THINKING_EFFORTS = ("low", "high", "max")


# The engine's tokenizer mode per architecture whose checkpoint ships a prompt encoder (``vllm/config/model.py:
# 709-717`` at v0.31.0): each mode wraps the checkpoint's tokenizer and renders with the engine's copy of the encoder.
ENCODER_RENDERERS = ENCODER_MODES


def engine_renderer(architectures: list[str]) -> str | None:
    """The engine's own renderer for a vendor-code checkpoint whose ``config.json`` names ``architectures``, as the
    engine's server picks it (``vllm/config/model.py:702-719`` at v0.31.0): ``"kimi_k3"`` for a Kimi K3 checkpoint,
    the tokenizer mode of ``ENCODER_RENDERERS`` for a checkpoint with a prompt encoder; None for every other, which
    the server renders through the class with the kwargs as the request gives them."""
    if KIMI_K3_ARCHITECTURE in architectures:
        return "kimi_k3"
    return next((ENCODER_RENDERERS[name] for name in architectures if name in ENCODER_RENDERERS), None)


def encoder_kwargs(kwargs: dict, reasoning_effort: object = None, flags: dict | None = None) -> dict:
    """``kwargs`` as ``build_chat_params`` (``vllm/entrypoints/openai/chat_completion/protocol.py:673-713`` at
    v0.35.0) hands them to one of the engine's encoder tokenizer modes for a request whose top-level
    ``reasoning_effort`` is ``reasoning_effort`` and whose top-level generation-prompt flags are ``flags``
    (``add_generation_prompt``, ``continue_final_message``). The request's top-level values are laid over the template
    kwargs (``merge_kwargs``, ``vllm/renderers/params.py:41-53``): a flag or an effort in ``chat_template_kwargs``
    never overrides the request's own, and an effort left out leaves the kwargs' one. When the request's kwargs name no
    ``enable_thinking``, an effort sets it to ``reasoning_effort != "none"``. The V3.2 and V4.1 modes read the flags;
    the V4 mode does not. The request's own objects are never written to."""
    kwargs = dict(kwargs)
    if reasoning_effort is not None:
        kwargs.setdefault("enable_thinking", reasoning_effort != "none")
        kwargs["reasoning_effort"] = reasoning_effort
    kwargs.update(flags or {})
    return kwargs


# The part types the engine's string content format writes as their text, joined with a newline
# (``vllm/entrypoints/chat_utils.py:1814-1853`` at v0.31.0); any other part takes the model's own placeholder there.
_TEXT_PARTS = ("text", "input_text", "output_text")


def as_the_renderer_hands_them(messages: list, content_format: str) -> list:
    """A deep copy of ``messages`` as the engine's renderer for a prompt-encoder checkpoint hands them to its tokenizer
    mode (``vllm/renderers/deepseek_v32.py:38-52`` and ``deepseek_v4.py:44-58`` at v0.31.0: ``parse_chat_messages`` in
    the mode's ``content_format``, then ``_postprocess_messages``, ``chat_utils.py:2084-2158``): under the ``string``
    format a list content becomes its text parts joined with a newline (a part of another type is refused: the engine
    writes the model's placeholder there, which the oracle does not derive); under ``openai`` the list stays. An
    assistant's ``reasoning`` reaches the mode under both of the engine's keys, ``reasoning`` and ``reasoning_content``,
    and a request's ``reasoning_content`` alone reaches it under neither (``_parse_chat_message_content``,
    ``chat_utils.py:2016-2045``: the engine reads ``reasoning`` and writes both; the engine's copies of the encoders
    read ``reasoning``). An assistant's empty ``tool_calls`` is dropped; a call whose arguments are a string gets the
    JSON text of the object they decode to (anything that does not decode to an object becomes ``{}``, as the engine
    coerces it), which the vendor's module decodes again; an object-form argument stays as given (the engine takes it
    as it is; a module that reads a string refuses it, and the refusal is recorded as such)."""
    shaped = []
    for message in copy.deepcopy(messages):
        if message.get("role") == "assistant":
            reasoning = message.pop("reasoning", None)
            message.pop("reasoning_content", None)
            if reasoning is not None:
                message["reasoning"] = message["reasoning_content"] = reasoning
        content = message.get("content")
        if content_format == "string" and isinstance(content, list):
            texts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind not in _TEXT_PARTS:
                    raise ValueError(
                        f"the engine's string content format writes a {kind!r} part as the model's placeholder, which "
                        "the prompt-encoder oracle does not derive"
                    )
                texts.append(str(part.get("text", "")))
            message["content"] = "\n".join(texts)
        calls = message.get("tool_calls")
        if message.get("role") == "assistant" and isinstance(calls, list):
            if not calls:
                del message["tool_calls"]
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or call.get("type", "function") != "function":
                    raise ValueError(
                        "the engine takes assistant tool_calls of type 'function' only; the request is refused"
                    )
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        decoded = json.loads(arguments)
                    except ValueError:
                        decoded = {}
                    function["arguments"] = json.dumps(decoded if isinstance(decoded, dict) else {}, ensure_ascii=False)
        shaped.append(message)
    return shaped


def deepseek_v32(
    module, messages: list, tools: list | None, kwargs: dict, last_role: str | None = None, tokens=None
) -> str:
    """``encode_messages`` as the ``deepseek_v32`` mode calls it (``vllm/tokenizers/deepseek_v32.py:22-65`` at v0.35.0)
    on the messages its renderer hands it (``as_the_renderer_hands_them``, the ``string`` content format): thinking on
    under ``thinking`` or ``enable_thinking``, off by default; the request's tools on a new leading system message;
    earlier reasoning dropped when the conversation's last message is a user turn (``last_role``, the request's, for
    the round trip's renders of the appended turn); ``add_generation_prompt`` (true when left out) and
    ``continue_final_message`` (false when left out) handed on as the request gives them."""
    thinking = bool(kwargs.get("thinking", False) or kwargs.get("enable_thinking", False))
    messages = as_the_renderer_hands_them(messages, "string")
    drop_thinking = (last_role or (messages[-1]["role"] if messages else None)) == "user"
    if tools:
        messages.insert(0, {"role": "system", "tools": copy.deepcopy(tools)})
    mode = "thinking" if thinking else "chat"
    return module.encode_messages(
        messages,
        thinking_mode=mode,
        drop_thinking=drop_thinking,
        add_generation_prompt=kwargs.get("add_generation_prompt", True),
        continue_final_message=kwargs.get("continue_final_message", False),
    )


def deepseek_v4(
    module, messages: list, tools: list | None, kwargs: dict, last_role: str | None = None, tokens=None
) -> str:
    """``encode_messages`` as the ``deepseek_v4`` mode calls it (``vllm/tokenizers/deepseek_v4.py:22-75``, the same at
    v0.31.0 and v0.35.0; it reads no generation-prompt flag): thinking on
    unless ``thinking`` or ``enable_thinking`` says off; tools on the first system message, made when there is none;
    the effort: no string gives ``high`` when thinking and none otherwise, ``none`` switches to chat, ``max`` stays,
    ``low``, ``minimal`` and ``medium`` become ``low``, anything else ``high``; ``drop_thinking`` as the request's
    kwarg, true by default. The messages as its renderer hands them (``as_the_renderer_hands_them``, the ``openai``
    content format: a list content stays a list)."""
    thinking = bool(kwargs.get("thinking")) or bool(kwargs.get("enable_thinking"))
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    mode = "thinking" if thinking else "chat"
    messages = as_the_renderer_hands_them(messages, "openai")
    if tools:
        index = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
        if index is None:
            messages.insert(0, {"role": "system"})
            index = 0
        messages[index]["tools"] = copy.deepcopy(tools)
    effort = kwargs.get("reasoning_effort")
    if not isinstance(effort, str):
        effort = "high" if thinking else None
    elif effort == "none":
        mode, effort = "chat", None
    elif effort == "max":
        effort = "max"
    elif effort in ("low", "minimal", "medium"):
        effort = "low"
    else:
        effort = "high"
    drop_thinking = kwargs.get("drop_thinking", True)
    return module.encode_messages(messages, thinking_mode=mode, drop_thinking=drop_thinking, reasoning_effort=effort)


# The grounding markers an assistant's content and reasoning may hold as special tokens under the engine's DeepSeek V4.1
# mode (``vllm/tokenizers/deepseek_v41.py:33-46`` at v0.35.0); every other added token an assistant's text spells is
# text there, as is every added token a user, a tool result, a call or a tool definition spells.
DEEPSEEK_V41_GROUNDING = frozenset(
    (
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    )
)
# The keys of a message that the V4.1 encoder reads and the mode takes out of what a request sends (``:30``).
DEEPSEEK_V41_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")
# What the V4.1 rule wraps a client's spelling of an added token in before the encoder runs, with a nonce of the render:
# two private-use code points, as the mode's own (``:28-29``). The text between them is encoded as text.
_SPELLED_OPEN, _SPELLED_CLOSE = "\ue000", "\ue001"


@dataclass(frozen=True)
class EncodedPrompt:
    """A prompt encoder's text with the ids its mode encodes it to, for a mode whose ids are not the text's."""

    text: str
    ids: list[int]


def added_tokens_pattern(tokens) -> re.Pattern | None:
    """A pattern that finds, at each position, the longest of ``tokens`` that starts there; None for no tokens."""
    ordered = sorted(tokens, key=len, reverse=True)
    return re.compile("|".join(re.escape(token) for token in ordered)) if ordered else None


def _spelled_as_text(pattern: re.Pattern | None, nonce: str):
    """A function that wraps every match of ``pattern`` in a string, so that it is encoded as the text it spells."""

    def wrap(text):
        if text is not None and not isinstance(text, str):
            raise ValueError(f"the engine's DeepSeek V4.1 mode takes text here, not {type(text).__name__}")
        if pattern is None or text is None:
            return text
        return pattern.sub(lambda match: f"{_SPELLED_OPEN}{nonce}:{match.group(0)}{_SPELLED_CLOSE}", text)

    return wrap


def _spelled_as_text_throughout(value, wrap):
    """``value`` with every key and string of it wrapped by ``wrap``."""
    if isinstance(value, dict):
        return {_spelled_as_text_throughout(k, wrap): _spelled_as_text_throughout(v, wrap) for k, v in value.items()}
    if isinstance(value, list):
        return [_spelled_as_text_throughout(v, wrap) for v in value]
    return wrap(value) if isinstance(value, str) else value


def _v41_tool_schema(tool: dict) -> dict:
    """A tool as the V4.1 mode lists it: its function without ``defer_loading`` and without the fields set to null."""
    function = {k: v for k, v in tool["function"].items() if k != "defer_loading" and v is not None}
    return {"type": "function", "function": function}


def _v41_deferred(tool: dict) -> bool:
    return bool(tool.get("defer_loading") or tool.get("function", {}).get("defer_loading"))


def _v41_messages(module, messages: list, client, assistant) -> list[dict]:
    """The request's messages as the V4.1 mode hands them to the encoder (``_normalize_messages``, ``:78-147`` at
    v0.35.0): five roles; the encoder's own keys taken out; a ``reasoning`` copied to ``reasoning_content``; text parts
    joined by a blank line, an image part as the module's placeholder (its index kept for the encoder), a
    ``tool_reference`` part as the tool's name (the names kept for ``_v41_with_updated_tools``); every added token a
    user, a tool result or a call spells wrapped by ``client``, an assistant's content and reasoning by ``assistant``;
    each call's arguments decoded as the module decodes them."""
    conversation = []
    image = 0
    for original in copy.deepcopy(messages):
        message = dict(original)
        for key in DEEPSEEK_V41_ENCODER_KEYS:
            message.pop(key, None)
        indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"the engine's DeepSeek V4.1 renderer refuses the role {role!r}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        wrap = assistant if role == "assistant" else client
        if "reasoning_content" in message:
            message["reasoning_content"] = wrap(message["reasoning_content"])
        content = message.get("content")
        if isinstance(content, list):
            parts, references = [], []
            for block in content:
                kind = block.get("type") if isinstance(block, dict) else None
                if kind in ("text", "input_text", "output_text"):
                    parts.append(wrap(block.get("text", "")))
                elif kind in ("image_url", "input_image", "image_pil", "image_embeds"):
                    parts.append(module.IMAGE_PLACEHOLDER)
                    indices.append(image)
                    image += 1
                elif kind == "tool_reference":
                    parts.append(client(block.get("name", "")))
                    references.append(block.get("name", ""))
                else:
                    raise ValueError(f"the engine's DeepSeek V4.1 renderer takes text and image parts, not {kind!r}")
            message["content"] = "\n\n".join(parts)
            if references:
                message["_tool_references"] = references
        elif content is not None:
            message["content"] = wrap(content)
        for call in message.get("tool_calls") or []:
            function = call["function"]
            function["name"] = client(function.get("name"))
            arguments = module.parse_tool_call_arguments(function.get("arguments"))
            function["arguments"] = _spelled_as_text_throughout(arguments, client)
        conversation.append(message)
    return conversation


def _v41_with_updated_tools(conversation: list[dict], tools: list | None) -> list[dict]:
    """The conversation with tool search's answer written in: the tools that the tool results of a run of user and
    tool messages name by ``tool_reference`` are listed, in the order named, on a system message of their own placed
    right after that run (V4.1 mode, v0.35.0). A request without tools lists none; a name the request's tools do not
    hold is refused."""
    by_name = {tool["function"]["name"]: tool for tool in tools or []}
    out: list[dict] = []
    waiting: list[dict] = []
    for index, message in enumerate(conversation):
        named = message.pop("_tool_references", [])
        if tools:
            for name in named:
                if name not in by_name:
                    raise ValueError(f"tool_reference {name!r} names no tool of the request")
                waiting.append(_v41_tool_schema(by_name[name]))
        out.append(message)
        run_goes_on = index + 1 < len(conversation) and conversation[index + 1].get("role") in ("user", "tool")
        if waiting and not run_goes_on:
            out.append({"role": "system", "content": "", "updated_tools": waiting})
            waiting = []
    return out


class SpelledTokens:
    """A checkpoint's added tokens as the V4.1 mode reads them, built once per checkpoint (``PromptEncoder.tokens``):
    their ids, a pattern for any of them and one that leaves out the grounding markers (``DEEPSEEK_V41_GROUNDING``),
    and, on first use, a tokenizer that knows none of them, which encodes a token's spelling as the text it spells."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.ids = dict(tokenizer.get_added_vocab())
        self.any = added_tokens_pattern(self.ids)
        self.not_grounding = added_tokens_pattern(token for token in self.ids if token not in DEEPSEEK_V41_GROUNDING)

    @functools.cached_property
    def as_text(self):
        """The checkpoint's tokenizer with its added tokens left out, and neither truncation nor padding."""
        from tokenizers import Tokenizer

        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("the engine's DeepSeek V4.1 mode needs a tokenizers-backed tokenizer")
        description = json.loads(backend.to_str())
        description["added_tokens"] = []
        without = Tokenizer.from_str(json.dumps(description))
        without.no_truncation()
        without.no_padding()
        return without

    def encode(self, prompt: str, nonce: str) -> EncodedPrompt:
        """The encoder's ``prompt`` as the V4.1 mode gives it back. Its text is the prompt with the wrappers of
        ``nonce`` taken off. Its ids: a prompt with no wrapper is encoded as the tokenizer encodes any text; otherwise
        an added token the encoder wrote (outside every wrapper) is its own id, and the text between two such tokens,
        wrapped spellings included, is one piece encoded by ``as_text``."""
        wrapped = f"{re.escape(_SPELLED_OPEN + nonce)}:(.*?){re.escape(_SPELLED_CLOSE)}"
        text = re.sub(wrapped, lambda match: match.group(1), prompt, flags=re.DOTALL)
        if nonce not in prompt or self.any is None:
            return EncodedPrompt(text, [int(i) for i in self.tokenizer.encode(prompt, add_special_tokens=False)])
        scan = re.compile(f"(?P<spelled>{wrapped})|(?P<token>{self.any.pattern})", re.DOTALL)
        ids: list[int] = []
        piece: list[str] = []
        at = 0
        for found in scan.finditer(prompt):
            piece.append(prompt[at : found.start()])
            at = found.end()
            if found.group("spelled") is not None:
                piece.append(found.group(2))
                continue
            ids += self.as_text.encode("".join(piece), add_special_tokens=False).ids
            ids.append(self.ids[found.group("token")])
            piece = []
        piece.append(prompt[at:])
        ids += self.as_text.encode("".join(piece), add_special_tokens=False).ids
        return EncodedPrompt(text, [int(i) for i in ids])


def deepseek_v41(
    module, messages: list, tools: list | None, kwargs: dict, last_role: str | None = None, tokens=None
) -> EncodedPrompt:
    """``encode_messages`` as the ``deepseek_v41`` mode calls it (``vllm/tokenizers/deepseek_v41.py:243-361`` at
    v0.35.0, under the ``DeepseekV41Renderer``, which asks for ids): the messages as ``_v41_messages`` gives them, with
    every added token a client spells wrapped so that it is encoded as text; the referenced tools listed after the
    turn that references them; the request's tools that are not deferred on the first system message without
    ``updated_tools``, made with empty content when there is none, and a request whose every tool is deferred refused;
    tool definitions, updated tools and a response format spelled as text throughout; thinking on unless ``thinking``
    or ``enable_thinking`` says off, ``none`` switching it off; the effort ``high`` by default, an int in 1..100 or a
    key of the module's ``REASONING_EFFORT_MAPPINGS``, else refused as the server refuses the request;
    ``drop_thinking`` as the request's kwarg, true by default; ``add_generation_prompt`` and
    ``continue_final_message`` as the request gives them. The ids are the mode's (``SpelledTokens.encode``)."""
    if tokens is None:
        raise ValueError("the engine's DeepSeek V4.1 mode encodes with the checkpoint's tokenizer; none was given")
    nonce = uuid.uuid4().hex
    client = _spelled_as_text(tokens.any, nonce)
    assistant = _spelled_as_text(tokens.not_grounding, nonce)
    conversation = _v41_with_updated_tools(_v41_messages(module, messages, client, assistant), tools)
    listed = [_v41_tool_schema(tool) for tool in tools or [] if not _v41_deferred(tool)]
    if tools and not listed:
        raise ValueError(
            "the engine's DeepSeek V4.1 mode needs one tool with defer_loading false; every tool is deferred"
        )
    if listed:
        system = next((m for m in conversation if m["role"] == "system" and "updated_tools" not in m), None)
        if system is None:
            system = {"role": "system", "content": ""}
            conversation.insert(0, system)
        system["tools"] = listed
    for message in conversation:
        for key in ("tools", "updated_tools", "response_format"):
            if key in message:
                message[key] = _spelled_as_text_throughout(message[key], client)
    thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        thinking, effort = False, None
    if effort is None:
        effort = "high"
    mappings = getattr(module, "REASONING_EFFORT_MAPPINGS", {})
    if not ((type(effort) is int and 1 <= effort <= 100) or (isinstance(effort, str) and effort in mappings)):
        raise ValueError(
            f"DeepSeek V4.1 reasoning_effort must be one of {', '.join(sorted(mappings))} or an int in [1, 100]; "
            f"the request gives {effort!r}"
        )
    prompt = module.encode_messages(
        conversation,
        thinking_mode="thinking" if thinking else "chat",
        drop_thinking=kwargs.get("drop_thinking", True),
        reasoning_effort=effort,
        image_order=[],
        add_generation_prompt=kwargs.get("add_generation_prompt", True),
        continue_final_message=kwargs.get("continue_final_message", False),
    )
    if not isinstance(prompt, str):
        raise ValueError(f"encode_messages gave {type(prompt).__name__}, not the prompt text")
    return tokens.encode(prompt, nonce)


ENCODER_RULES = {"deepseek_v32": deepseek_v32, "deepseek_v4": deepseek_v4, "deepseek_v41": deepseek_v41}


@dataclass(frozen=True)
class EngineEncoder:
    """The engine's copy of a prompt encoder, as ``engine_encoders.toml`` pins it: ``path`` in ``repo`` at ``commit``
    (the release ``ref``), its bytes pinned by ``sha256``."""

    repo: str
    ref: str
    commit: str
    path: str
    sha256: str

    @property
    def source(self) -> str:
        """What a line's provenance names as the copy's source: the repository at the release."""
        return f"{self.repo}@{self.ref}"


def engine_encoder(renderer: str, pins: Path = ENGINE_ENCODERS) -> EngineEncoder:
    """The engine's copy of the encoder its tokenizer mode ``renderer`` renders with, as ``pins`` pins it; a mode the
    file does not pin is refused, since the engine's copy for it is unknown."""
    pinned = tomllib.loads(pins.read_text(encoding="utf-8"))
    engine, encoders = pinned["vllm"], pinned["encoders"]
    if renderer not in encoders:
        raise ValueError(f"{pins.name} pins no copy of the engine's encoder for the {renderer!r} tokenizer mode")
    copy_ = encoders[renderer]
    return EngineEncoder(engine["repo"], engine["ref"], engine["commit"], copy_["path"], copy_["sha256"])


class PromptEncoder:
    """The engine's copy of a checkpoint's prompt encoder, called as the engine's tokenizer mode for the checkpoint's
    architecture calls it: ``encode`` gives the prompt text and ids for a request's messages, tools and template
    kwargs (``encoder_kwargs``), ``render`` the text alone. ``name``, ``sha256`` and ``source`` are what the provenance
    names; ``tokenizer`` is the checkpoint's, which the mode encodes with."""

    def __init__(self, module, renderer: str, name: str, sha256: str, source: str, tokenizer=None) -> None:
        self.module, self.renderer, self.name, self.sha256, self.source = module, renderer, name, sha256, source
        self.tokenizer = tokenizer

    @functools.cached_property
    def tokens(self) -> SpelledTokens | None:
        """The checkpoint's added tokens, read once: a recording renders through one encoder many times."""
        return None if self.tokenizer is None else SpelledTokens(self.tokenizer)

    def prompt(self, messages: list, tools: list | None, kwargs: dict, last_role: str | None = None):
        tokens = self.tokens if self.renderer == "deepseek_v41" else None
        prompt = ENCODER_RULES[self.renderer](self.module, messages, tools, kwargs, last_role, tokens)
        if not isinstance(prompt, (str, EncodedPrompt)):
            raise ValueError(f"{self.name}: encode_messages gave {type(prompt).__name__}, not the prompt text")
        return prompt

    def render(self, messages: list, tools: list | None, kwargs: dict, last_role: str | None = None) -> str:
        prompt = self.prompt(messages, tools, kwargs, last_role)
        return prompt.text if isinstance(prompt, EncodedPrompt) else prompt

    def encode(self, messages: list, tools: list | None, kwargs: dict) -> tuple[str, list[int]]:
        """The text and the ids the mode gives: its own ids for a mode that encodes the text in parts (V4.1's), else
        the text encoded by the tokenizer with no special tokens added."""
        prompt = self.prompt(messages, tools, kwargs)
        if isinstance(prompt, EncodedPrompt):
            return prompt.text, prompt.ids
        return prompt, [int(i) for i in self.tokenizer.encode(prompt, add_special_tokens=False)]


def load_module(path: Path):
    """The prompt encoder imported from its staged file, by path: the module is the vendor's, run here only."""
    name = f"bellwether_vendor_{path.stem}_{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{path.name}: not importable as a module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "encode_messages", None)):
        raise ValueError(f"{path.name}: the module defines no encode_messages")
    return module


def prompt_encoder(model: str, revision: str, renderer: str | None, tokenizer=None) -> PromptEncoder | None:
    """The prompt encoder for the vendor-code oracle of a checkpoint the engine's server renders with one: the ENGINE's
    copy of the module for the tokenizer mode of the checkpoint's architecture (``renderer``, one of ``ENCODER_RULES``;
    ``engine_encoder`` pins the copy), which ``bellwether sandbox-record`` stages under ``ENGINE_DIR_ENV`` and which is
    checked against its pinned sha256 before it is imported. The engine picks the mode by architecture alone, so the
    copy renders whether the checkpoint ships a module of its own (never run, as the engine's server never reads it),
    a template beside it, or a template and no module (DeepSeek-V3.2-Exp). None for a checkpoint of another
    architecture that ships no module (one whose class renders the format, Kimi-K3's); one that ships a module for such
    an architecture is refused, since how its encoder is called is unknown. Sandbox only."""
    directory = checkpoint_dir(model, revision)
    name = vendor_encoder(directory)
    if name is None and renderer not in ENCODER_RULES:
        return None
    require_sandbox(model)
    if renderer not in ENCODER_RULES:
        raise ValueError(
            f"{model} ships a prompt encoder ({name}) for an architecture the engine's server renders with no "
            "tokenizer mode of its own; the vendor-code oracle cannot tell how the encoder is called"
        )
    pinned = engine_encoder(renderer)
    root = os.environ.get(ENGINE_DIR_ENV)
    path = Path(root) / pinned.path if root else None
    if path is None or not path.is_file():
        raise ValueError(
            f"{model} is rendered by the engine's own copy of the {renderer} prompt encoder ({pinned.source}, "
            f"{pinned.path}); the sandbox holds no copy of it: `bellwether sandbox-record` stages it"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pinned.sha256:
        raise ValueError(
            f"{path}: sha256 {digest} is not the pinned {pinned.sha256} of {pinned.source}; nothing of it is imported"
        )
    return PromptEncoder(load_module(path), renderer, pinned.path, pinned.sha256, pinned.source, tokenizer)


# The Kimi line's tokenizer module among a checkpoint's files (its ``auto_map`` names the class): the id form's key.
KIMI_TOKENIZER_MODULE = "tokenization_kimi"
# How a served Kimi model writes a tool call's id: the tool's name and the call's place in the turn, which the engine's
# reader for the family takes the name back from (``vllm/tool_parsers/kimi_k2_tool_parser.py`` at v0.31.0).
KIMI_CALL_ID = "functions.{name}:{index}"


def call_id_form(tokenizer: object) -> str | None:
    """The form a served model of the checkpoint's vendor writes a tool call's id in, for a vendor whose chat templates
    may render a call by its id and never by its name: the Kimi line's ``functions.<name>:<index>`` for a checkpoint
    whose tokenizer is the Kimi class (``tokenization_kimi.py``); None for every other checkpoint. The round trip
    gives a hand-written case's calls ids of this form when the template writes the id and not the name
    (``roundtrip.RoundtripOracle.with_vendor_call_ids``), so the reference carries what the model writes."""
    module = getattr(type(tokenizer), "__module__", None) or ""
    return KIMI_CALL_ID if module.rsplit(".", 1)[-1] == KIMI_TOKENIZER_MODULE else None


def kimi_k3_kwargs(kwargs: dict, reasoning_effort: object = None) -> dict:
    """``kwargs`` as the engine's Kimi K3 renderer hands them to the class for a request whose top-level
    ``reasoning_effort`` is ``reasoning_effort``.

    Two steps of the server at v0.31.0. ``build_chat_params`` (``vllm/entrypoints/openai/chat_completion/protocol.py:
    568-596``) folds the request's top-level ``reasoning_effort`` into the template kwargs over one of the same name,
    and, when the request's kwargs name no ``enable_thinking``, derives it as ``reasoning_effort != "none"``. Then
    ``_apply_k3_thinking_kwargs`` (``vllm/renderers/kimi_k3.py:48-66``): ``enable_thinking`` is taken out and becomes
    ``thinking`` unless one is given; ``reasoning_effort`` is taken out and ``none`` switches ``thinking`` off unless
    one is given, any other value becomes ``thinking_effort`` unless one is given; a ``thinking_effort`` outside the
    renderer's three is refused, as the server refuses the request with a 400. The request's own objects are never
    written to.
    """
    kwargs = dict(kwargs)
    if reasoning_effort is not None:
        kwargs.setdefault("enable_thinking", reasoning_effort != "none")
        kwargs["reasoning_effort"] = reasoning_effort
    enable_thinking = kwargs.pop("enable_thinking", None)
    if enable_thinking is not None:
        kwargs.setdefault("thinking", enable_thinking)
    effort = kwargs.pop("reasoning_effort", None)
    if effort == "none":
        kwargs.setdefault("thinking", False)
    elif effort is not None:
        kwargs.setdefault("thinking_effort", effort)
    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in KIMI_K3_THINKING_EFFORTS:
        supported = ", ".join(KIMI_K3_THINKING_EFFORTS)
        raise ValueError(f"Kimi K3 supports thinking_effort values: {supported}; the request gives {thinking_effort!r}")
    return kwargs


def incremental_pieces(tokenizer, ids: list[int]) -> list[str]:
    """Each id's text as an incremental decode gives it: the text the id adds, or ``""`` while it ends inside a
    character, which a later id completes.

    A window of ids before the new one is decoded with it, from where the last piece started, so that a tokenizer
    whose decode depends on its left context reads it, and the cost stays linear in the output's length.
    """
    pieces: list[str] = []
    prefix = read = 0
    for end in range(1, len(ids) + 1):
        before = tokenizer.decode(ids[prefix:read], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        after = tokenizer.decode(ids[prefix:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if len(after) > len(before) and not after.endswith("\ufffd"):
            pieces.append(after[len(before) :])
            prefix, read = read, end
        else:
            pieces.append("")
    return pieces


def packages() -> dict:
    """What the provenance of a vendor-code case adds: the sandbox's image and the vendor's packages it imports."""
    import importlib.metadata

    found: dict = {"sandbox_image": os.environ.get(IMAGE_ENV, "")}
    for package in ("tiktoken", "sentencepiece", "protobuf", "mistral-common"):
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found
