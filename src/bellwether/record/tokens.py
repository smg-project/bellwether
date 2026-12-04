"""The reference tokenize and detokenize oracle: the tokenizer the render oracle encodes a prompt with.

A ``tokenize`` case gives a ``text`` and whether special tokens are added (``add_special_tokens``, true when left
out, as a tokenize route takes it); its line records the ids and the vocabulary piece of each id. A ``detokenize``
case gives a ``text`` whose ids, as ``tokenize`` gives them, are decoded; its line records those ids as
``output_ids``, the text of a whole decode and the text each id adds under an incremental decode (``DecodeStream``),
with special tokens skipped or kept (``skip_special_tokens``, true when left out, as an output is decoded).

The tokenizer is ``HfTemplateOracle``'s: the checkpoint's ``tokenizer.json`` read with ``tokenizers`` where the
render oracle encodes a prompt with it, else the transformers class it loads; both halves of a case, the ids and
their decode, come from that one tokenizer. Nothing of a vendor's code is run, so a checkpoint whose tokenizer is
the vendor's own class is not recorded here.
"""

from __future__ import annotations

from dataclasses import dataclass

from tokenizers.decoders import DecodeStream

from .reference import HfTemplateOracle

SOURCE = "hf-tokenizer"

# The fields of a case's request, each with the value a request that leaves it out gets.
FLAGS = {
    "tokenize": {"add_special_tokens": True},
    "detokenize": {"add_special_tokens": True, "skip_special_tokens": True},
}


@dataclass(frozen=True)
class Tokenized:
    ids: list[int]
    pieces: list[str]


@dataclass(frozen=True)
class Detokenized:
    ids: list[int]
    text: str
    pieces: list[str]


class TokensOracle:
    def __init__(self, model: str, revision: str) -> None:
        renderer = HfTemplateOracle(model, revision, False)
        self.tokenizer = renderer.tokenizer
        self.encoder = renderer.encoder

    def tokenize(self, request: dict) -> Tokenized:
        text, flags = read_request("tokenize", request)
        ids = self.encode(text, flags["add_special_tokens"])
        if self.encoder is not None:
            pieces = [self.encoder.id_to_token(i) for i in ids]
        else:
            pieces = [str(piece) for piece in self.tokenizer.convert_ids_to_tokens(ids)]
        return Tokenized(ids, pieces)

    def detokenize(self, request: dict) -> Detokenized:
        text, flags = read_request("detokenize", request)
        ids = self.encode(text, flags["add_special_tokens"])
        skip = flags["skip_special_tokens"]
        backend = self.encoder if self.encoder is not None else getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("the tokenizer has no tokenizers backend, so it gives no incremental decode")
        if self.encoder is not None:
            whole = self.encoder.decode(ids, skip_special_tokens=skip)
        else:
            whole = self.tokenizer.decode(ids, skip_special_tokens=skip)
        stream = DecodeStream(skip_special_tokens=skip)
        return Detokenized(ids, str(whole), [stream.step(backend, i) or "" for i in ids])

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        if self.encoder is not None:
            return [int(i) for i in self.encoder.encode(text, add_special_tokens=add_special_tokens).ids]
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=add_special_tokens)]

    def provenance(self) -> dict:
        import tokenizers
        import transformers

        return {
            "oracle": "tokenizers:tokenizer.json"
            if self.encoder is not None
            else f"transformers:{type(self.tokenizer).__name__}",
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "tokenizer_class": type(self.tokenizer).__name__,
        }


def read_request(kind: str, request: dict) -> tuple[str, dict[str, bool]]:
    """The case's text and its flags, each flag the request leaves out at its default."""
    text = request.get("text")
    if not isinstance(text, str) or not text:
        raise ValueError(f"a {kind} case's request needs `text`, a string that is not empty")
    unknown = sorted(set(request) - {"text", *FLAGS[kind]})
    if unknown:
        raise ValueError(f"a {kind} case's request takes `text` and {', '.join(FLAGS[kind])}, not {', '.join(unknown)}")
    flags = {name: request.get(name, default) for name, default in FLAGS[kind].items()}
    wrong = sorted(name for name, value in flags.items() if not isinstance(value, bool))
    if wrong:
        raise ValueError(f"a {kind} case's {', '.join(wrong)} must be true or false")
    return text, flags
