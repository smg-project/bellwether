"""The roundtrip parse oracle: the checkpoint's own template renders the message an output must parse to.

The design's first parse authority is the round trip: for a well-formed output, rendering the parsed
assistant message through the model's template must reproduce the output text. Recording runs it
the other way round. The corpus states the message; the template renders it as the final assistant
turn after the generation prompt; the turn up to where generation stops is the output the parsers
must turn back into that message, and its token ids are the engine chunks a replay feeds.

The round trip proves a call reached the turn by renaming it (``check_every_call_is_rendered``). A vendor whose
templates write a call by its id and never by its name (the Kimi K2 line: ``<|tool_call_begin|>{{ id }}``, the name
inside the id a served model writes, ``functions.<name>:<index>``) would have every hand-written call case refused,
since those cases carry no id. For such a checkpoint the round trip first gives the case's calls the ids the model
writes (``vendor.call_id_form``, ``RoundtripOracle.with_vendor_call_ids``), the renaming probe renames the id with the
call, and the recorded reference keeps the ids; a template that writes the name gets none.

Generation stops on vLLM's stop set: the ``eos_token_id`` of the checkpoint's generation config
(``generation_config.json``, else ``config.json`` as ``GenerationConfig.from_model_config`` reads it)
and the tokenizer's eos, when it has one (``SamplingParams.update_from_generation_config``). That is
vLLM's stop set within one limit. vLLM reads ``config.json`` through the config class of its model
type, whose defaults count, and here that class is transformers' own for a model type transformers
knows; vendor code is never run. So a default eos that ``config.json`` does not state is missed when
the class is the vendor's (``auto_map``), whose code vLLM runs under ``--trust-remote-code``, or
vLLM's own (``_CONFIG_REGISTRY`` in ``vllm/transformers_utils/config.py``). Only a checkpoint that
ships no ``generation_config.json`` can be affected. The
output is the text before the first stop id in the rendered turn, after which the turn may hold only
whitespace and further stop ids. A template that writes no end marker (GLM's) gives the whole turn,
provided the next message, a user message after content or a tool message after tool calls, opens
with a stop id. Any other turn is reported and not recorded, and so is a message whose own text
(content, reasoning, a call's name or arguments) holds a stop id, since generation would stop inside
it. The line records the stop id and where it was found, in the turn or in the next message.
transformers' ``generate`` stops on the generation config's ids alone. Where that would end an output
elsewhere (Qwen3.5-9B's config lists only ``<|endoftext|>``, and its turns end with the tokenizer's
``<|im_end|>``), the output still ends where vLLM stops, as serving engines do. The ids ``generate``
stops on and the file they come from are a fact of the checkpoint, not of a case: ``record`` keeps
them in each parse set's table in ``sets.toml`` and prints one line for the model when some outputs
end on an id ``generate`` does not stop on. The generation config must be cached at the revision or
known absent: offline, transformers takes a file that is merely not cached for one the repository
does not ship.

A template that does not extend the generation prompt when the turn is appended cannot serve as
this oracle for that case (DeepSeek-R1 never renders ``<think>``, so no rendered turn extends its
``<think>`` prompt; Qwen3 with thinking switched off cannot render reasoning). Such a case is
reported and not recorded, and the run exits 1; recording it is left to the manifest's next
authority, which nothing here invokes.

A template of the parts format (``content_format``) gets every content as a list of typed parts; an arm
that writes that list through ``| string`` or ``~`` renders its Python repr around the text (the
Sports-Basketball template's system and assistant arms do, while its user arm iterates the parts). The
engine renders the same, so a render case keeps the repr; a parse case's output would carry it and no
parser could return the message from it, so such a case is reported and not recorded
(``check_no_content_is_stringified``), like a turn that does not extend the prompt.

The output follows the generation prompt, so a request that asks for no generation prompt or for
the final message to be continued cannot be recorded this way and is rejected.

The template gets every assistant message, the request's history and the final turn alike, as vLLM
gives it to a template (``_postprocess_messages`` in ``vllm/entrypoints/chat_utils.py`` at v0.31.0,
the release whose image bellwether pins): a call's arguments become the object they decode to,
anything that does not decode to a JSON object becomes ``{}``, and an empty ``tool_calls`` is
dropped. SGLang differs: at 7d22b7a8 (``normalize_assistant_tool_call_arguments``) it rejects a
string that is not a JSON object, except under Kimi-K3's encoding, and leaves missing or null
arguments as they are. That difference is recorded here, not decided. Every message's content
reaches the template in the content format vLLM selects for it (``content_format``), so a call's
turn without content is ``[]`` or ``""``, never None, which GLM's templates would write out as the
text ``None``, and a tool result is its text. A parse case's own call must
carry its arguments as a JSON object string, the one a parser returns: that is a rule of the corpus,
not of an engine. A template that cannot take an object (DeepSeek's concatenate the string) fails the
case: that is a finding about the template and the engines, reported, never worked around. The
reference message keeps the JSON string, spelled as a parser returns it
(``with_arguments_as_parsers_return_them``).

The output's ids are the tokenizer's encoding of the output text, the turn up to its stop id, and they
must decode back to it. A normalizer that applies a Unicode normalization form can change the text
before it is split: Qwen3's NFC writes U+09DF, a composition exclusion, as U+09AF U+09BC, so text
that holds the one code point does not come back (#57). For such a case, and only then, the ids come
from a copy of the tokenizer whose normalizer leaves out NFC, NFD, NFKC and NFKD, inside a
``Sequence`` too, and keeps every other step; the text stays as the corpus wrote it.

A transformers class may split with a pipeline of its own that cannot write the vocabulary of the
checkpoint's ``tokenizer.json``: ``LlamaTokenizer`` installs a ``Metaspace`` pre-tokenizer whatever
the file holds, and over a byte-level vocabulary, where no piece starts with U+2581, its ids lose every
space and line break. On such a checkpoint, and only for a text the class's ids do not give back,
the ids and the incremental decode are the file's, the encoder the render half records with
(``file_encoder``). A case whose ids do not give back its text in any of these ways is reported and
not recorded.

Next to the ids the oracle records the text each token contributes under the tokenizer's incremental
decode (``DecodeStream``), the pieces a replay feeds with each id: a token that does not complete a
character contributes nothing, and the token that completes it carries the whole character. Joined,
the pieces must give back the output text; a case where they do not is reported and not recorded.
"""

from __future__ import annotations

import copy
import functools
import json
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from tokenizers import Tokenizer, normalizers, pre_tokenizers
from tokenizers.decoders import DecodeStream
from tokenizers.normalizers import Normalizer

from . import clock, draws, vendor
from .content_format import ContentFormat, in_content_format
from .reference import HfTemplateOracle, as_vllm_gives_it, checkpoint_file

SOURCE = "roundtrip"
GENERATION_CONFIG = "generation_config.json"


@dataclass
class OutputText:
    text: str
    output_ids: list[int]
    output_pieces: list[str]
    finish_reason: str
    end_of_turn: dict
    ids_without_unicode_normalization: bool
    content_format: ContentFormat
    developer_role: str
    template_source: str
    # The ids the round trip gave the message's calls, in order, when the template renders a call by its id and not
    # its name (``RoundtripOracle.with_vendor_call_ids``); None when the calls were rendered as the case gives them.
    tool_call_ids: list[str] | None = None


class RoundtripOracle:
    def __init__(self, model: str, revision: str, vendor_code: bool = False) -> None:
        self.renderer = HfTemplateOracle(model, revision, vendor_code)
        self.tokenizer = self.renderer.tokenizer
        self.generate_eos_ids, self.generation_config_source = generation_eos_ids(model, revision)
        # The form a served model of the checkpoint's vendor writes a call's id in, for a vendor whose templates may
        # render the id and not the name (the Kimi line); None for every other checkpoint (``with_vendor_call_ids``).
        self.call_id_form = vendor.call_id_form(self.tokenizer) if vendor_code else None
        # vLLM's stop set: the generation config's eos_token_id and the tokenizer's eos, when it has one.
        eos = self.tokenizer.eos_token_id
        self.stop_ids = set(self.generate_eos_ids) | ({eos} if eos is not None else set())
        if not self.stop_ids:
            raise ValueError(
                f"{model} at {revision} has no stop id: neither its generation config nor its tokenizer names an eos, "
                "so nothing ends a turn"
            )

    def render_output(self, request: dict, message: dict) -> OutputText:
        """The output text and ids for ``message`` as the final assistant turn of ``request``."""
        if request.get("add_generation_prompt") is False or request.get("continue_final_message"):
            raise ValueError(
                "a parse case's request must end at the generation prompt; `add_generation_prompt: false` and "
                "`continue_final_message` cannot be recorded by the round trip"
            )
        messages = request["messages"]
        kwargs = {"tools": request.get("tools"), **dict(request.get("chat_template_kwargs") or {})}
        # As the engine's own renderer for the checkpoint hands them to the class, when it has one (Kimi K3's).
        kwargs = self.renderer.engine_kwargs(request, kwargs)
        # The role the request ends on: a prompt encoder that reads it (DeepSeek V3.2's drops earlier reasoning after
        # a user turn) reads the request's for the appended turn too, so that the turn extends the prompt.
        self.prompt_last_role = messages[-1].get("role") if messages else None
        prompt = self.chat(messages, kwargs, generation_prompt=True)
        check_parse_call_arguments(message)
        message, call_ids = self.with_vendor_call_ids(messages, kwargs, message)
        assistant = {"role": "assistant", **self.as_given(message)}
        self.check_no_stop_id_in_the_message(assistant)
        rendered = self.chat([*messages, assistant], kwargs, generation_prompt=False)
        self.check_every_call_is_rendered(messages, kwargs, message, rendered)
        self.check_every_part_is_rendered(messages, kwargs, message, rendered)
        self.check_every_part_keeps_its_edges(messages, kwargs, message, rendered)
        self.check_every_argument_is_rendered(messages, kwargs, message, rendered)
        self.check_every_argument_keeps_its_type(messages, kwargs, request.get("tools"), message, rendered)
        self.check_every_string_keeps_its_quotes(messages, kwargs, message, rendered)
        # What the engine writes after the generation prompt (``turn_after_the_prompt``), and the request's
        # conversation the rendering begins with.
        conversation, turn = self.turn_after_the_prompt(messages, kwargs, prompt, rendered)
        self.check_no_content_is_stringified(message, turn, kwargs.get("tools"))
        cut = stop_in_turn(self.tokenizer, turn, self.stop_ids)
        if cut is None:
            if conversation != prompt:
                # The engine's encoders close every turn with a stop id; a turn read after the conversation is not
                # searched for its end in a next message's rendering.
                raise ValueError(
                    "no stop id closes the turn appended to a final assistant turn; the round trip does not read "
                    "where such a turn ends from a next message"
                )
            continued = self.render_next_message(messages, assistant, message, kwargs)
            cut = stop_at_next_message(self.tokenizer, prompt, rendered, continued, self.stop_ids)
        if cut.after.strip():
            name = self.tokenizer.convert_ids_to_tokens(cut.stop_id)
            raise ValueError(
                f"the turn goes on after stop id {cut.stop_id} ({name!r}): {turn[len(cut.text) :][:80]!r}; "
                "the template writes more of the turn after the point where generation stops"
            )
        text = cut.text
        output_ids, ids_without_unicode_normalization, decoder = self.encode_output(text)
        if decoder is None:  # a vendor's slow tokenizer
            output_pieces = vendor.incremental_pieces(self.tokenizer, output_ids)
        else:
            stream = DecodeStream(skip_special_tokens=False)
            output_pieces = [stream.step(decoder, token) or "" for token in output_ids]
        if "".join(output_pieces) != text:
            raise ValueError("the output's tokens do not give back its text under the tokenizer's incremental decode")
        finish_reason = "tool_calls" if message.get("tool_calls") else "stop"
        end_of_turn = {"stop_id": cut.stop_id, "found_by": cut.found_by}
        return OutputText(
            text,
            output_ids,
            output_pieces,
            finish_reason,
            end_of_turn,
            ids_without_unicode_normalization,
            self.renderer.content_format(kwargs.get("tools")),
            self.renderer.developer_role(kwargs.get("tools")),
            self.renderer.template_source(kwargs.get("tools")),
            call_ids,
        )

    def chat(self, messages: list, kwargs: dict, *, generation_prompt: bool) -> str:
        """The template's rendering of ``messages`` as vLLM hands them to the template for the request
        (``HfTemplateOracle.for_template``): each content in the content format the engine selects for the template,
        so a null content is ``[]`` or ``""``, never None, and a tool result is its text; each assistant message's
        calls as ``as_vllm_gives_it`` gives them; a developer message as a system message when the template names no
        developer role; rendered with the template the engine's server resolves for the request
        (``HfTemplateOracle.template_text``: the processor's for a request without tools when the checkpoint ships
        one), handed over explicitly as the render oracle hands it. A checkpoint with a prompt encoder renders through
        it instead, the messages as sent, as the render oracle does."""
        tools = kwargs.get("tools")
        if self.renderer.prompt_encoder is not None:
            # The generation-prompt flag goes to the encoder as to a template, over any the request's kwargs give, as
            # the engine lays the request's own flags over them; the modes that read it (V3.2's and V4.1's at
            # v0.35.0) open the assistant's turn only for the prompt. A parse case never continues a final message.
            last_role = getattr(self, "prompt_last_role", None)
            kwargs = {**kwargs, "add_generation_prompt": generation_prompt, "continue_final_message": False}
            return self.renderer.prompt_encoder.render(messages, tools, kwargs, last_role)
        template = self.renderer.template_text(tools)
        if template is not None:
            kwargs = {**kwargs, "chat_template": template}
        # At the render oracle's own instant, as its renders are.
        clock.pin_template_clock(self.renderer.rendered_at)
        # Under equal draws: a round trip compares two renders, and a template that draws would give each its own.
        with draws.equal_draws():
            return self.tokenizer.apply_chat_template(
                self.renderer.for_template(messages, tools),
                tokenize=False,
                add_generation_prompt=generation_prompt,
                **kwargs,
            )

    def turn_after_the_prompt(self, messages: list, kwargs: dict, prompt: str, rendered: str) -> tuple[str, str]:
        """What precedes the turn in ``rendered`` (the conversation with the turn appended), and the turn: the text the
        engine writes after the generation ``prompt``.

        Through a template, and through a prompt encoder whose rendering extends the prompt, the turn is what follows
        the prompt, and anything else is refused, as before.

        The engine's copies of the DeepSeek V3.2 and V4.1 encoders at v0.35.0 write the generation prompt after a final
        assistant turn too, and no header between two assistant turns, so for a request that ends on an assistant turn
        the rendering does not begin with the prompt:

        - V4.1 (``vllm/tokenizers/deepseek_v41_encoding.py``): after the last message, an assistant one not left open
          included (lines 557-561), ``<｜Assistant｜>`` and then ``<think>`` in thinking mode (the final turn is at or
          after the last user turn) and ``</think>`` in chat mode (562-571). An assistant turn is
          ``{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>`` (line 45), its reasoning ``reasoning_content`` and
          ``</think>`` in thinking mode after the last user turn and nothing otherwise (469, 494-508); the header is
          written only after a user, developer or later system turn, or a final assistant one (526-571), never between
          two assistant turns.
        - V3.2 (``vllm/tokenizers/deepseek_v32_encoding.py``): after a final assistant turn when the generation
          prompt is asked for, ``<｜Assistant｜>`` and ``<think>`` in thinking mode, ``</think>`` in chat mode
          (284-289). An assistant turn is ``{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>`` (45), its
          reasoning followed by ``</think>`` in thinking mode after the last user turn (256-268, which refuses such a
          turn with neither reasoning nor calls).
        - V4 (``vllm/tokenizers/deepseek_v4_encoding.py``): the header follows a user, developer or system turn only
          (418-431), so its rendering extends the prompt and the turn is read as before.

        There the turn is what follows the request's conversation rendered without a generation prompt, which both the
        prompt and the rendering must begin with, and the header is what the prompt adds to it. The turn must fit the
        header (``check_the_turn_fits_the_header``). A template's rendering is never read this way."""
        if rendered.startswith(prompt):
            return prompt, rendered[len(prompt) :]
        if self.renderer.prompt_encoder is not None and messages and messages[-1].get("role") == "assistant":
            conversation = self.chat(messages, kwargs, generation_prompt=False)
            if prompt.startswith(conversation) and rendered.startswith(conversation):
                turn = rendered[len(conversation) :]
                self.check_the_turn_fits_the_header(prompt[len(conversation) :], turn)
                return conversation, turn
        raise ValueError(
            "the template does not extend the generation prompt when the turn is appended; "
            "the round trip is lossy for this case"
        )

    def check_the_turn_fits_the_header(self, header: str, turn: str) -> None:
        """The turn read after a final assistant turn is rendered with no header, so it must continue the header the
        engine generates after: a header that opens the reasoning (ends with the encoder's ``thinking_start_token``)
        takes a turn that closes it once (one ``thinking_end_token``) and does not open it again before that; any other
        header (the encoders end it with ``thinking_end_token``)
        takes a turn with no reasoning, so neither token may appear in it. Otherwise the recorded output would hold an
        opener or a closer the engine never writes there; the case is refused."""
        module = self.renderer.prompt_encoder.module
        opener = getattr(module, "thinking_start_token", "<think>")
        closer = getattr(module, "thinking_end_token", "</think>")
        if header.endswith(opener):
            if turn.count(closer) != 1 or opener in turn[: turn.find(closer)]:
                raise ValueError(
                    f"the turn appended to a final assistant turn does not close the reasoning the generation prompt "
                    f"opens with exactly one {closer!r} and no {opener!r} before it; the round trip is lossy for this "
                    "case"
                )
        elif opener in turn or closer in turn:
            raise ValueError(
                f"the turn appended to a final assistant turn holds {opener!r} or {closer!r} after a generation prompt "
                "that does not open the reasoning; the round trip is lossy for this case"
            )

    def check_no_stop_id_in_the_message(self, assistant: dict) -> None:
        """No string of the message, as the template gets it, may hold a stop id.

        Generation stops at the first stop id, and the turn is searched by id, so a stop token in the message's own
        content, reasoning or call arguments would end the output inside the message: the case would be recorded
        short when only whitespace follows the token, and refused as if the template went on after generation stops
        otherwise. ``</s>`` is ordinary HTML and a stop token of several checkpoints. Each string is tokenized on its
        own, as the output is; a call's arguments are read as the template gets them, decoded, keys included.
        """
        for where, text in strings_of(assistant):
            for token in self.tokenizer.encode(text, add_special_tokens=False):
                if token in self.stop_ids:
                    name = self.tokenizer.convert_ids_to_tokens(token)
                    raise ValueError(
                        f"the message's own text holds stop id {token} ({name!r}) in {where}: generation stops there, "
                        "so no output carries the message whole"
                    )

    def with_vendor_call_ids(self, messages: list, kwargs: dict, message: dict) -> tuple[dict, list[str] | None]:
        """The message with the ids a served model of the checkpoint's vendor writes (``vendor.call_id_form``), when
        its calls carry none and the template renders a call's id and not its name; otherwise the message as given,
        and None.

        The Kimi K2 templates write ``<|tool_call_begin|>{{ id }}<|tool_call_argument_begin|>{{ arguments }}`` for a
        call and never its name: the served model puts the name inside the id (``functions.<name>:<index>``) and the
        family's readers take it back from there. A hand-written case's calls carry no id, so renaming a call left
        the rendered turn as it was and ``check_every_call_is_rendered`` refused every call case of the line. With
        the ids the template renders what the model writes, the renaming probe renames the id with the call
        (``renamed``), and the recorded reference keeps the ids (``calls_with_ids``), which the gateway returns as
        the model wrote them. A template that writes the name (Kimi K3's) gets no ids, so its reference stays as it
        was; a call that carries an id keeps it, whatever the template does with it.
        """
        calls = message.get("tool_calls") or []
        if self.call_id_form is None or not calls or any("id" in call for call in calls):
            return message, None
        try:
            plain = self.chat(
                [*messages, {"role": "assistant", **as_vllm_gives_it(message)}], kwargs, generation_prompt=False
            )
            renamed_plain = self.chat(
                [*messages, {"role": "assistant", **as_vllm_gives_it(renamed(message, 0))}],
                kwargs,
                generation_prompt=False,
            )
        except Exception:
            return message, None  # the template read the name (it failed on the renamed call): no ids
        if renamed_plain != plain:
            return message, None  # the template writes the name: the calls stay as the case gives them
        ids = [self.call_id_form.format(name=call["function"]["name"], index=index) for index, call in enumerate(calls)]
        return calls_with_ids(message, ids), ids

    def render_next_message(self, messages: list, assistant: dict, message: dict, kwargs: dict) -> str:
        """The conversation rendered with the next message after the turn, for a turn that holds no stop id."""
        try:
            return self.chat([*messages, assistant, *next_messages(message)], kwargs, generation_prompt=False)
        except Exception as err:
            raise ValueError(
                f"no stop id in the turn, and the template cannot render the next message: {type(err).__name__}: {err}"
            ) from err

    def encode_output(self, text: str) -> tuple[list[int], bool, Tokenizer | None]:
        """Ids that decode back to ``text``, whether they leave out the tokenizer's Unicode normalization, and the
        tokenizer whose incremental decode reads them (None for a vendor's slow tokenizer, which has no backend).

        The tokenizer's own ids come first, so every case they give back keeps the ids it was recorded with. Only
        when they decode to other text do the ids come from the copy without Unicode normalization, and only if
        those decode back to the text. Only when neither gives the text back, on a checkpoint whose class cannot
        write a space, do the ids come from the checkpoint's ``tokenizer.json`` (``file_encoder``), read back by
        the file's own decoder; otherwise the case is rejected.
        """
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        ids = [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]
        if self.tokenizer.decode(ids) == text:
            return ids, False, backend
        if (tokenizer := self.tokenizer_without_unicode_normalization) is not None:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if self.tokenizer.decode(ids) == text:
                return ids, True, backend
        if (encoder := self.file_encoder) is not None:
            ids = encoder.encode(text, add_special_tokens=False).ids
            if encoder.decode(ids, skip_special_tokens=False) == text:
                return ids, False, encoder
        raise ValueError("the output text does not survive a tokenize-detokenize round trip")

    @functools.cached_property
    def file_encoder(self) -> Tokenizer | None:
        """The checkpoint's ``tokenizer.json`` as the render half reads it (``HfTemplateOracle.encoder``), for a
        checkpoint whose transformers class cannot write a space; ``None`` for every other checkpoint.

        ``LlamaTokenizer`` builds its backend with a ``Metaspace`` pre-tokenizer whatever pipeline the file holds.
        Over a byte-level vocabulary no piece starts with the pre-tokenizer's mark, U+2581, so the class's ids lose
        every space and line break and no output text that holds one comes back from them. The file's own pipeline
        writes them, and the render half already encodes such a checkpoint's prompts with it.
        """
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None or not splits_on_a_mark_no_piece_starts_with(backend):
            return None
        return self.renderer.encoder

    @functools.cached_property
    def tokenizer_without_unicode_normalization(self) -> Tokenizer | None:
        """A copy of the tokenizer whose normalizer leaves out the Unicode normalization forms.

        ``None`` when the normalizer applies none: the copy would differ from the tokenizer only in going through
        tokenizers instead of transformers, and that is no reason to give a case other ids. The oracle's own
        tokenizer is never changed. The copy encodes as transformers' ``encode`` does: without truncation or
        padding, and splitting special tokens only when the checkpoint asks for it (``split_special_tokens``, which
        ``to_str`` does not carry).
        """
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None or not applies_unicode_normalization(backend.normalizer):
            return None
        tokenizer = Tokenizer.from_str(backend.to_str())
        tokenizer.normalizer = without_unicode_normalization(tokenizer.normalizer)
        tokenizer.no_truncation()
        tokenizer.no_padding()
        tokenizer.encode_special_tokens = self.tokenizer.split_special_tokens
        return tokenizer

    def as_given(self, message: dict) -> dict:
        """The assistant turn as the renderer takes it, for the case's own render and for every variant the checks
        render: a prompt encoder gets it as the vendor's own tests hand it, each call's arguments the JSON object
        string a parser returns (DeepSeek V3.2's module decodes that string itself, and refuses an object); a template
        gets the object the engine's postprocessing gives it. One choice for every site, so that a check's variant
        renders under the encoder instead of failing in it and being skipped."""
        if self.renderer.prompt_encoder is not None:
            return as_the_encoder_takes_it(message)
        return as_vllm_gives_it(message)

    def check_every_call_is_rendered(self, messages: list, kwargs: dict, message: dict, rendered: str) -> None:
        """Every call of the message must reach the rendered turn.

        Renaming a call, or adding a key to its arguments, must change what the template renders. A template that
        drops tool calls (Phi-4-mini's, Hunyuan-A13B's) or renders only some of them would otherwise give an output a
        parser cannot turn back into the message, and the case would be recorded lossy. Two renders per call; a
        template that fails on the change has read the call.
        """
        renamed_call = functools.partial(renamed, id_form=self.call_id_form)
        for index, call in enumerate(message.get("tool_calls") or []):
            for change, what in ((renamed_call, "renaming"), (with_marker_argument, "adding an argument to")):
                variant = {"role": "assistant", **self.as_given(change(message, index))}
                try:
                    again = self.chat([*messages, variant], kwargs, generation_prompt=False)
                except Exception:
                    continue
                if again == rendered:
                    raise ValueError(
                        f"the template does not render every tool call: {what} call {index} "
                        f"({call['function']['name']}) leaves the rendered turn as it was, so the output would not "
                        "carry it"
                    )

    def check_every_part_is_rendered(self, messages: list, kwargs: dict, message: dict, rendered: str) -> None:
        """The message's reasoning and its content, each when it has any, must reach the rendered turn.

        Changing either must change what the template renders, as changing a call must
        (``check_every_call_is_rendered``). A template that never reads ``reasoning_content`` (Phi-4-mini's, Hermes-4's,
        the Qwen2.5 checkpoints') or that writes a message's calls in place of its content (xLAM-2's) would otherwise
        give an output without that part: a parser that is right returns none of it, and would be judged wrong against
        the message. One render per part; a template that fails on the change has read the part.
        """
        for part, what in (("reasoning_content", "reasoning"), ("content", "content")):
            text = message.get(part)
            if not isinstance(text, str) or not text:
                continue
            variant = {"role": "assistant", **self.as_given({**message, part: text + MARKER})}
            try:
                again = self.chat([*messages, variant], kwargs, generation_prompt=False)
            except Exception:
                continue
            if again == rendered:
                raise ValueError(
                    f"the template does not render the message's {what}: changing its {part} leaves the rendered turn "
                    "as it was, so the output would not carry it"
                )

    def check_every_part_keeps_its_edges(self, messages: list, kwargs: dict, message: dict, rendered: str) -> None:
        """Whitespace at either edge of the message's reasoning and its content must reach the rendered turn too.

        Removing a part's first or last character, when it is whitespace, must change what the template renders, as
        changing the part must (``check_every_part_is_rendered``). A template that trims the content before writing it
        (Qwen 3.5's ``|trim``, and Gemma 4's, GLM's and Seed-OSS's) would otherwise give an output without that
        whitespace, and a parser that returns what the model wrote would be judged wrong against the message
        (bellwether #81). Removing one character catches a template that strips only some whitespace as well. At most
        two renders per part, and only for a part with whitespace at an edge; a template that fails on the change has
        read the part.
        """
        for part, what in (("reasoning_content", "reasoning"), ("content", "content")):
            text = message.get(part)
            if not isinstance(text, str) or not text:
                continue
            for edge, char, rest in (("first", text[0], text[1:]), ("last", text[-1], text[:-1])):
                if not char.isspace():
                    continue
                variant = {"role": "assistant", **self.as_given({**message, part: rest})}
                try:
                    again = self.chat([*messages, variant], kwargs, generation_prompt=False)
                except Exception:
                    continue
                if again == rendered:
                    raise ValueError(
                        f"the template trims the message's {what}: removing its {edge} character, {char!r}, leaves "
                        "the rendered turn as it was, so the output would not carry it"
                    )

    def check_no_content_is_stringified(self, message: dict, turn: str, tools: list | None) -> None:
        """The message's content must reach the turn as text, never as the Python repr of its parts list.

        A template of the parts format (``content_format``) gets the content as a list of typed parts, as the engine
        hands it (``in_content_format``). An arm that writes that list through ``| string`` or ``~`` renders the
        list's Python repr, ``[{'type': 'text', 'text': ...}]``, around the text: the Sports-Basketball template's
        system and assistant arms do, while its user arm iterates the parts. The engine renders the same, so a
        render case keeps the repr. A parse case's output would carry it too, and no parser returns the message from
        it: the reference content sits inside a string the model never writes, and the other checks pass because the
        text is in there and changes with it. Such a case is refused, like a turn that does not extend the prompt,
        instead of being recorded as a round trip nothing can pass. The repr is looked for in the turn alone, so a
        stringified history turn in the prompt refuses nothing; a content without parts (none) is never looked for,
        since ``[]`` is ordinary text in a call's arguments.
        """
        if self.renderer.content_format(tools) != "openai":
            return
        parts = in_content_format([{"role": "assistant", "content": message.get("content")}], "openai")[0]["content"]
        if not parts:
            return
        stringified = repr(parts)
        if stringified in turn:
            raise ValueError(
                "the template stringifies the message's content: the turn carries the parts list's Python repr "
                f"{stringified[:60]!r} where the text should be, so no output carries the content as written"
            )

    def check_every_argument_is_rendered(self, messages: list, kwargs: dict, message: dict, rendered: str) -> None:
        """Every argument of every call must reach the rendered turn, and so must every null inside one.

        Removing an argument, or an entry whose value is null from an object at any depth inside one, must change what
        the template renders, as renaming a call must (``check_every_call_is_rendered``). A template that writes
        nothing for a value (MiniMax M3's leaves out every null, at every depth) would otherwise give an output that
        does not hold it, and a parser that is right could not return it. One render per argument and per nested
        null; a template that fails on the change has read the argument.
        """
        for index, call in enumerate(message.get("tool_calls") or []):
            arguments = json.loads(call["function"]["arguments"])
            for path, value in argument_entries(arguments):
                variant = {"role": "assistant", **self.as_given(without_entry(message, index, path))}
                try:
                    again = self.chat([*messages, variant], kwargs, generation_prompt=False)
                except Exception:
                    continue
                if again == rendered:
                    null = ", whose value is null" if value is None else ""
                    raise ValueError(
                        f"the template writes nothing for argument {entry_name(path)} of call {index} "
                        f"({call['function']['name']}){null}: removing it leaves the rendered turn as it was, so the "
                        "output would not carry it"
                    )

    def check_every_argument_keeps_its_type(
        self, messages: list, kwargs: dict, tools: list | None, message: dict, rendered: str
    ) -> None:
        """Every argument of the message's calls must come back from the output with its JSON type.

        A template that writes arguments as tags (``<parameter=to>\\nnull\\n</parameter>``) leaves a value's type to the
        reader, which takes it from the tool's declared parameter types: for a parameter declared a string, vLLM v0.31.0
        keeps the text ``null`` as the string "null" (``rust/src/parser/src/tool/parameters.rs:294-302``), and ``false``
        or ``2`` as strings too (``:332``); smg does the same. So a top-level argument whose JSON type the declared
        ``type`` does not admit (an int is also a number) is rendered again with each candidate of another type and the
        same text in its place: for a value that is not a string, ``json.dumps`` of it (with non-ASCII text escaped and
        as it is) and Python's ``str`` of it, as strings; for a string, what ``json.loads`` makes of it, when that is
        not a string. Where no type is declared (no function of that name, no properties, no entry for the name, or no
        ``type`` that is a string or a list of strings), the readers already differ (smg infers JSON, vLLM keeps a
        string), so the output must carry the type by itself: every value is checked, and a string also takes the Python
        literal it spells (``True``, ``False``, ``None``). A render that equals the turn as recorded means the output
        does not carry the value's type, and the case is refused. A template that fails on a candidate is skipped for
        that candidate, as in ``check_every_call_is_rendered``. A template that writes JSON (Qwen3-8B's) renders
        ``null`` and ``"null"`` differently, so those cases pass.

        A null under declared types other than a string alone is checked against the text ``None`` only: every reader
        turns the text ``null`` into null there (the same vLLM lines, and its test
        ``string_param_preserves_literal_null_text`` at ``:706``), but vLLM's parser, as ``vllm serve`` runs it
        (``vllm/tool_parsers/utils.py``, ``coerce_to_schema_type``), reads ``None`` as the string "None", and
        Qwen3-Coder's template writes a null that way.

        The guard's stated limit: only top-level arguments are checked; values nested inside arrays and objects are
        not.
        """
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call["function"]["name"]
            for name, value in json.loads(call["function"]["arguments"]).items():
                types = declared_types(tools, function, name)
                for candidate in same_text_candidates(value, types):
                    variant = {"role": "assistant", **self.as_given(with_argument(message, index, name, candidate))}
                    try:
                        again = self.chat([*messages, variant], kwargs, generation_prompt=False)
                    except Exception:
                        continue
                    if again == rendered:
                        raise ValueError(type_not_carried(function, name, value, candidate, types))

    def check_every_string_keeps_its_quotes(self, messages: list, kwargs: dict, message: dict, rendered: str) -> None:
        """A quote inside what the template writes for an argument must be told apart from the quotes around it.

        A template that writes every value between double quotes as it is (Llama 4's ``"%s"``) gives a string that
        holds a ``"`` the same byte inside the value as at its end, so no reader can tell where the value ends: the
        engines' own readers fail the turn and give it back as text, and the case would be recorded with a reference no
        parser can return (bellwether's Llama 4 sets held a few such cases, ``call-nested-arguments`` among them). A
        list or an object between those quotes is Python's repr of it, which quotes an element that holds a ``'`` with
        ``"``, so an apostrophe at any depth loses the case the same way. For every argument that is a list, an object
        or a string holding a quote, the call is rendered twice more with a string marker in the argument's place: what
        the two renders share before and after the marker is what the template writes around a string value there, and
        when that ends and starts with the same quote, the value's own rendering, between the same bytes in the turn,
        must not hold it. Where it does, the call is rendered once more with a string holding that quote in the
        argument's place: a template that writes it as it is escapes nothing, and the case is refused; one that escapes
        it (JSON's ``\\"``) passes, as does one whose repr switched the value's own quotes (``"O'Brien"`` between
        ``'``) or that delimits the value otherwise (a tag). A template that fails on a render is skipped for it, as in
        ``check_every_call_is_rendered``. Two or three renders per such argument, none for a case without one.
        """
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call["function"]["name"]
            for name, value in json.loads(call["function"]["arguments"]).items():
                if not (isinstance(value, list | dict) or (isinstance(value, str) and any(q in value for q in QUOTES))):
                    continue
                framed = [
                    self.render_variant(messages, kwargs, with_argument(message, index, name, marker))
                    for marker in FRAMING_MARKERS
                ]
                if None in framed:
                    continue
                before, after = shared_around(*framed)
                quote = before[-1:]
                if not quote or quote not in QUOTES or not after.startswith(quote):
                    continue  # the template writes no quote of its own around a string there
                if len(rendered) < len(before) + len(after) or not (
                    rendered.startswith(before) and rendered.endswith(after)
                ):
                    continue  # the value is written otherwise than a string there (a list bare, say)
                if quote not in rendered[len(before) : len(rendered) - len(after)]:
                    continue
                probe = f"{MARKER}{quote}{MARKER}"
                again = self.render_variant(messages, kwargs, with_argument(message, index, name, probe))
                if again is None or probe not in again:
                    continue  # escaped or respelled, so a reader can tell the quote inside from the one around
                raise ValueError(
                    f"the template writes argument {name} of call {index} ({function}) between two {quote!r} and a "
                    f"{quote!r} inside it as it is, so no reader can tell where the value ends in the output"
                )

    def render_variant(self, messages: list, kwargs: dict, message: dict) -> str | None:
        """The conversation rendered with ``message`` as its final turn, as the checks render their variants of the
        case's message; None when the template fails on it."""
        variant = {"role": "assistant", **self.as_given(message)}
        try:
            return self.chat([*messages, variant], kwargs, generation_prompt=False)
        except Exception:
            return None

    def provenance(self) -> dict:
        return self.renderer.provenance()

    def generate_stop(self) -> dict:
        """The ids transformers' ``generate`` stops on and the file they come from, as a parse set's table in sets.toml
        holds them; nothing for a checkpoint that ships neither file, which transformers could not load a model from."""
        if self.generation_config_source is None:
            return {}
        return {"generate_stop_ids": self.generate_eos_ids, "generate_stop_ids_from": self.generation_config_source}

    def stop_sets_differ(self, model: str, recorded: list[int]) -> str | None:
        """One line for the run when some of the ``recorded`` outputs end on a stop id ``generate`` does not stop on.

        vLLM stops on the generation config's ids and the tokenizer's eos, ``generate`` on the generation config's ids
        alone, so the two differ when an output ends on the tokenizer's eos and the generation config does not list it.
        The outputs still end where vLLM stops, as serving engines do.
        """
        if self.generation_config_source is None:
            return None
        outside = Counter(stop_id for stop_id in recorded if stop_id not in self.generate_eos_ids)
        if not outside:
            return None
        named = ", ".join(f"{i} ({self.tokenizer.convert_ids_to_tokens(i)!r})" for i in sorted(outside))
        return (
            f"stop sets differ for {model}: transformers' generate stops on {self.generate_eos_ids} "
            f"({self.generation_config_source}), so {outside.total()} of the {len(recorded)} outputs recorded here "
            f"end on a stop id it does not stop on: {named}"
        )


def generation_eos_ids(model: str, revision: str) -> tuple[list[int], str | None]:
    """The ``eos_token_id`` transformers' ``generate`` stops on, and the file it comes from.

    ``generate`` reads ``generation_config.json``, else ``config.json`` through ``GenerationConfig.from_model_config``,
    which takes a value the top level leaves unset from ``text_config`` (or ``decoder``, ``generator``). The model
    config it is given is the one ``model_config`` builds.
    """
    from transformers import GenerationConfig

    path = checkpoint_file(model, revision, GENERATION_CONFIG)
    if path is not None:
        source, config = GENERATION_CONFIG, GenerationConfig.from_dict(json.loads(path.read_text()))
    else:
        path = checkpoint_file(model, revision, "config.json")
        if path is None:
            return [], None
        source, config = "config.json", GenerationConfig.from_model_config(model_config(json.loads(path.read_text())))
    eos = config.eos_token_id
    return ([] if eos is None else [eos] if isinstance(eos, int) else [int(i) for i in eos]), source


def model_config(values: dict):
    """``config.json`` as the model config vLLM gives ``GenerationConfig.from_model_config``, without vendor code.

    vLLM gives it the config object, which carries its class's defaults: ``{"model_type": "llama"}`` states no eos,
    and ``LlamaConfig``'s is 2. For a model type transformers knows, that is transformers' class, built the way
    ``AutoConfig.from_pretrained`` builds it. Any other model type's class is the vendor's code, named by ``auto_map``,
    which bellwether never runs (nor ``trust_remote_code``): its values are read as written, and a default eos that
    class would set is not seen.
    """
    from transformers import CONFIG_MAPPING

    model_type = values.get("model_type")
    if isinstance(model_type, str) and model_type in CONFIG_MAPPING:
        return CONFIG_MAPPING[model_type].from_dict(values)
    return values


@dataclass
class Cut:
    """Where generation that stops on a set of ids ends the output: the text before the stop id, the stop id, the step
    that found it, and what the turn holds after the stop id other than further stop ids."""

    text: str
    stop_id: int
    found_by: str
    after: str = ""


def with_offsets(tokenizer, text: str) -> list[tuple[int, tuple[int, int]]]:
    """Each token of ``text`` with the characters it spans: the fast tokenizer's offset mapping, or, for a vendor's
    slow tokenizer, which has none, the piece its incremental decode gives each token, in order. A token that ends
    inside a character spans nothing, and the one that completes it spans the whole character."""
    if getattr(tokenizer, "backend_tokenizer", None) is not None:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(zip(encoded["input_ids"], encoded["offset_mapping"], strict=True))
    ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    pieces = vendor.incremental_pieces(tokenizer, ids)
    if "".join(pieces) != text:
        raise ValueError("the tokenizer's ids do not decode back to the text, so no token has a place in it")
    spans, at = [], 0
    for piece in pieces:
        spans.append((at, at + len(piece)))
        at += len(piece)
    return list(zip(ids, spans, strict=True))


def stop_in_turn(tokenizer, turn: str, stop_ids: set[int]) -> Cut | None:
    """Where the first stop id in the rendered ``turn`` ends the output; None when the turn holds none.

    What the turn holds after it, further stop ids left out, is kept in ``after``: the round trip records a turn only
    when that is whitespace (Phi-4-mini writes ``<|end|><|endoftext|>``), since anything else is part of the turn the
    template renders after generation stops.
    """
    tokens = with_offsets(tokenizer, turn)
    for index, (token, (start, end)) in enumerate(tokens):
        if token not in stop_ids:
            continue
        after, position = [], end
        for later, (later_start, later_end) in tokens[index + 1 :]:
            if later in stop_ids:
                after.append(turn[position:later_start])
                position = later_end
        after.append(turn[position:])
        return Cut(turn[:start], token, "turn", "".join(after))
    return None


def stop_at_next_message(tokenizer, prompt: str, rendered: str, continued: str, stop_ids: set[int]) -> Cut:
    """Where a turn with no stop id ends: the whole turn is the output when the next message opens with a stop id,
    right where the turn ends and on a token boundary (GLM's role tags); a ValueError says why it ends nowhere.

    ``rendered`` is the conversation that ends with the turn, after the generation ``prompt``; ``continued`` is the same
    conversation with the next message after the turn, and it must extend ``rendered``, or what follows the turn is
    unknown.
    """
    if not continued.startswith(rendered):
        raise ValueError(
            "no stop id in the turn, and the template renders the turn differently once the next message follows it, "
            "so what follows the turn is unknown"
        )
    turn, tail = rendered[len(prompt) :], continued[len(prompt) :]
    for token, (start, end) in with_offsets(tokenizer, tail):
        if end <= len(turn):  # the turn's own, a zero-width token at its end (trim_offsets) among them
            continue
        name = tokenizer.convert_ids_to_tokens(token)
        if start == len(turn) and token in stop_ids:
            return Cut(turn, token, "next-message")
        if start == len(turn):
            raise ValueError(
                f"no stop id in the turn, and the next message opens with {name!r} ({token}), not a stop id"
            )
        raise ValueError(
            "no stop id in the turn, and no token starts where the turn ends once the next message follows it "
            f"(the first one after it is {name!r} ({token}))"
        )
    raise ValueError("no stop id in the turn, and nothing follows it")


def next_messages(message: dict) -> list[dict]:
    """What continues the conversation after ``message``: a user message after content, a tool message per call after
    tool calls, each with its call's id when the call has one."""
    calls = message.get("tool_calls") or []
    if not calls:
        return [{"role": "user", "content": "Thanks."}]
    return [
        {
            "role": "tool",
            **({"tool_call_id": call["id"]} if "id" in call else {}),
            "name": call["function"]["name"],
            "content": "{}",
        }
        for call in calls
    ]


def strings_of(value: object, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string in ``value``, each key of a mapping included, with where it is (``tool_calls[0].function.name``)."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            yield where, str(key)
            yield from strings_of(item, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from strings_of(item, f"{path}[{index}]")


UNICODE_NORMALIZATION = (normalizers.NFC, normalizers.NFD, normalizers.NFKC, normalizers.NFKD)


def splits_on_a_mark_no_piece_starts_with(backend: Tokenizer) -> bool:
    """Whether ``backend`` splits with a ``Metaspace`` pre-tokenizer whose mark, the character it writes each space
    as at the head of the next word, no piece of the vocabulary starts with: such a pipeline has no id to write a
    space with. A special token that holds the mark inside its name (``<｜begin▁of▁sentence｜>``) writes none."""
    pre_tokenizer = backend.pre_tokenizer
    if not isinstance(pre_tokenizer, pre_tokenizers.Metaspace):
        return False
    return not any(piece.startswith(pre_tokenizer.replacement) for piece in backend.get_vocab())


def applies_unicode_normalization(normalizer: Normalizer | None) -> bool:
    """Whether ``normalizer`` is a Unicode normalization form (NFC, NFD, NFKC, NFKD) or a ``Sequence`` holding one."""
    if isinstance(normalizer, normalizers.Sequence):
        return any(map(applies_unicode_normalization, normalizer))
    return isinstance(normalizer, UNICODE_NORMALIZATION)


def without_unicode_normalization(normalizer: Normalizer | None) -> Normalizer | None:
    """``normalizer`` less its Unicode normalization forms (NFC, NFD, NFKC, NFKD), inside a ``Sequence`` too.

    Every other step stays: SentencePiece's ``Prepend`` and ``Replace`` steps, which write U+2581 at the start and
    for each space, are how the model writes text, and ids built without them are ids no model emits. ``None`` when
    no step is left.
    """
    if isinstance(normalizer, UNICODE_NORMALIZATION):
        return None
    if isinstance(normalizer, normalizers.Sequence):
        steps = [step for step in map(without_unicode_normalization, normalizer) if step is not None]
        return normalizers.Sequence(steps) if steps else None
    return normalizer


def with_arguments_as_parsers_return_them(message: dict) -> dict:
    """A copy of a parse case's message with each call's arguments spelled as a parser returns them.

    vLLM's tool parsers build a call's arguments with ``json.dumps(..., ensure_ascii=False)`` of the object they read:
    keys in their order, non-ASCII as it is, ``", "`` and ``": "`` between items. A corpus case keeps the spelling its
    source wrote (tau2's trajectories write compact JSON), and the template renders the object whatever the spelling,
    so the reference states the arguments in the one spelling a parser gives back. ``check_parse_call_arguments`` has
    made sure each is a JSON object string.
    """
    if not message.get("tool_calls"):
        return message
    message = copy.deepcopy(message)
    for call in message["tool_calls"]:
        function = call["function"]
        function["arguments"] = json.dumps(json.loads(function["arguments"]), ensure_ascii=False)
    return message


def as_the_encoder_takes_it(message: dict) -> dict:
    """A copy of an assistant message as a prompt encoder takes it: the calls checked as ``as_vllm_gives_it`` checks
    them (objects of type ``function``), an empty ``tool_calls`` dropped, each call's arguments left the string the
    corpus gives (``check_parse_call_arguments``), which the vendor's module decodes itself, and the message's
    ``reasoning_content`` handed as ``reasoning`` too: the engine's conversation carries an assistant's reasoning under
    both keys and the engine's copies of the encoders read ``reasoning`` (``vendor.as_the_renderer_hands_them``)."""
    checked = as_vllm_gives_it(message)
    if checked is message:  # no calls to check: the request's own object is never written to
        checked = dict(message)
    if checked.get("reasoning_content") is not None and checked.get("reasoning") is None:
        checked["reasoning"] = checked["reasoning_content"]
    if "tool_calls" not in checked:
        return checked
    for call, given in zip(checked["tool_calls"], message["tool_calls"], strict=True):
        call["function"]["arguments"] = given["function"]["arguments"]
    return checked


def check_parse_call_arguments(message: dict) -> None:
    """The corpus's rule for a parse case: each call carries its arguments as the JSON object string a parser returns.

    vLLM v0.31.0 would give the template ``{}`` for missing, empty or non-object arguments; a case that relies on that
    states no string for a parser to return, so it is reported, not recorded.
    """
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments")
        try:
            value = json.loads(arguments)
        except (TypeError, json.JSONDecodeError):
            value = None
        if not isinstance(value, dict):
            raise ValueError(
                "a parse case's call must carry its arguments as a JSON object string (a rule of the corpus): "
                f"{arguments!r}"
            )


MARKER = "bellwether_marker"


def argument_entries(arguments: dict) -> Iterator[tuple[tuple[str | int, ...], object]]:
    """Each argument, and each entry whose value is null in an object at any depth inside one, by its path."""
    for key, value in arguments.items():
        yield (key,), value
        yield from nested_nulls(value, (key,))


def nested_nulls(value: object, path: tuple[str | int, ...]) -> Iterator[tuple[tuple[str | int, ...], object]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if item is None:
                yield (*path, key), None
            else:
                yield from nested_nulls(item, (*path, key))
    elif isinstance(value, list):
        for position, item in enumerate(value):
            yield from nested_nulls(item, (*path, position))


def entry_name(path: tuple[str | int, ...]) -> str:
    """``options.unit`` for a key inside an argument, ``items[0].unit`` through a list."""
    name = str(path[0])
    for part in path[1:]:
        name += f"[{part}]" if isinstance(part, int) else f".{part}"
    return name


def without_entry(message: dict, index: int, path: tuple[str | int, ...]) -> dict:
    """A copy of the message whose call ``index`` lacks the argument, or the entry inside one, at ``path``."""
    message = copy.deepcopy(message)
    function = message["tool_calls"][index]["function"]
    arguments = json.loads(function["arguments"])
    parent = arguments
    for part in path[:-1]:
        parent = parent[part]
    del parent[path[-1]]
    function["arguments"] = json.dumps(arguments)
    return message


def renamed(message: dict, index: int, id_form: str | None = None) -> dict:
    """A copy of the message whose call ``index`` is named ``MARKER``; under ``id_form``, a call whose id is the form
    over its name gets the form over ``MARKER`` too, as the model would write the renamed call's id."""
    message = copy.deepcopy(message)
    call = message["tool_calls"][index]
    if id_form is not None and call.get("id") == id_form.format(name=call["function"]["name"], index=index):
        call["id"] = id_form.format(name=MARKER, index=index)
    call["function"]["name"] = MARKER
    return message


def calls_with_ids(message: dict, ids: list[str] | None) -> dict:
    """A copy of the message whose calls carry ``ids``, in order (the ids the round trip gave them,
    ``RoundtripOracle.with_vendor_call_ids``); the message as given when there are none."""
    if not ids:
        return message
    message = copy.deepcopy(message)
    for call, call_id in zip(message["tool_calls"], ids, strict=True):
        call["id"] = call_id
    return message


def with_marker_argument(message: dict, index: int) -> dict:
    """A copy of the message whose call ``index`` carries one more argument, ``MARKER``."""
    message = copy.deepcopy(message)
    function = message["tool_calls"][index]["function"]
    function["arguments"] = json.dumps({**json.loads(function["arguments"]), MARKER: MARKER})
    return message


def with_argument(message: dict, index: int, name: str, value: object) -> dict:
    """A copy of the message whose call ``index`` carries ``value`` as its argument ``name``, in the same place."""
    message = copy.deepcopy(message)
    function = message["tool_calls"][index]["function"]
    function["arguments"] = json.dumps({**json.loads(function["arguments"]), name: value})
    return message


QUOTES = ('"', "'")
# Two strings of one length with no character in common: rendered in turn in an argument's place, the renders share
# exactly what the template writes around a string value there.
FRAMING_MARKERS = ("ab" * 8, "cd" * 8)


def shared_around(text: str, other: str) -> tuple[str, str]:
    """What ``text`` and ``other`` share before and after the part where they differ: two renders of a conversation
    that differ in one value alone share what the template writes around it."""
    start = len(os.path.commonprefix([text, other]))
    tail = len(os.path.commonprefix([text[start:][::-1], other[start:][::-1]]))
    return text[:start], text[len(text) - tail :] if tail else ""


def declared_types(tools: list | None, function: str, parameter: str) -> list[str] | None:
    """The types the request's tools declare for ``parameter`` of ``function``, or None when they declare none.

    The type is the ``type`` of ``parameters.properties[parameter]`` in the first function of that name, a string or a
    list of strings.
    """
    schema = next((t["function"] for t in tools or [] if (t.get("function") or {}).get("name") == function), {})
    properties = (schema.get("parameters") or {}).get("properties")
    entry = properties.get(parameter) if isinstance(properties, dict) else None
    kind = entry.get("type") if isinstance(entry, dict) else None
    if isinstance(kind, str):
        return [kind]
    if isinstance(kind, list) and kind and all(isinstance(k, str) for k in kind):
        return kind
    return None


def json_types(value: object) -> set[str]:
    """The JSON types ``value`` has; an int is also a number."""
    if value is None:
        return {"null"}
    if isinstance(value, bool):
        return {"boolean"}
    if isinstance(value, int):
        return {"integer", "number"}
    if isinstance(value, float):
        return {"number"}
    if isinstance(value, str):
        return {"string"}
    return {"array"} if isinstance(value, list) else {"object"}


PYTHON_LITERALS = {"True": True, "False": False, "None": None}


def json_readings(value: str) -> list:
    """The value a string's text reads as JSON, when that is not a string; none otherwise."""
    try:
        parsed = json.loads(value)
    except ValueError:
        return []
    return [] if isinstance(parsed, str) else [parsed]


def same_text_candidates(value: object, types: list[str] | None) -> list:
    """Values of another type that a template may write as it writes ``value``, whose declared ``types`` may be None.

    There are none when the declared types admit the value. A null under declared types other than a string alone has
    one: the string "None". Every reader reads the text ``null`` back as null there, but vLLM's parser
    (``vllm/tool_parsers/utils.py``, ``coerce_to_schema_type``) reads only ``null`` as null, and a template that writes
    values with Jinja's ``string`` (Qwen3-Coder's) writes a null as ``None``.
    """
    if value is None and types is not None and set(types) != {"string"}:
        return ["None"]
    if types is not None and json_types(value) & set(types):
        # The declared types admit the value. A string whose text is JSON of another type the union admits is the
        # exception: a template writes the string "null" as it writes null, and vLLM's parser tries every other declared
        # type before a string, so a reader hands back null. The text None is not one: vLLM reads only null as null.
        others = set(types) - {"string"}
        if not isinstance(value, str) or not others:
            return []
        return [reading for reading in json_readings(value) if json_types(reading) & others]
    if not isinstance(value, str):
        # transformers' tojson writes non-ASCII text as it is; json.dumps's default escapes it.
        return list(dict.fromkeys([json.dumps(value), json.dumps(value, ensure_ascii=False), str(value)]))
    candidates = []
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = value
    if not isinstance(parsed, str):
        candidates.append(parsed)
    if types is None and value in PYTHON_LITERALS:
        candidates.append(PYTHON_LITERALS[value])
    return candidates


def type_not_carried(function: str, name: str, value: object, candidate: object, types: list[str] | None) -> str:
    """Why a case is refused when ``candidate`` renders as ``value``, argument ``name`` of a call to ``function``."""
    said = f"the template renders {function}'s {name} {named(value)} as it renders {named(candidate)}"
    if types is None:
        return f"{said}, and the tools declare no type for {name}, so no reader can tell the two apart in the output"
    kinds = " or ".join(kind if kind == "null" else f"{'an' if kind[:1] in 'aeiou' else 'a'} {kind}" for kind in types)
    if isinstance(value, str) and json_types(value) & set(types):
        reading = json.dumps(candidate)
        return (
            f"{said}, and the tool declares {name} {kinds}; vLLM's parser tries {reading} before a string, so it "
            f"hands back {reading}"
        )
    if value is None and set(types) != {"string"}:
        return (
            f"{said}, and vLLM reads the text None as the string 'None' under {kinds}, "
            "so it does not get null back from the output"
        )
    return f"{said}, and the tool declares {name} {kinds}, so no reader gets {named(value)} back from the output"


def named(value: object) -> str:
    """How a reason names a value: a string as the string it is, anything else as JSON."""
    return f"the string {value!r}" if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
