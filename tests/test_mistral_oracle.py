"""The mistral_common oracle: render, tokenize, detokenize (streaming) and parse round trip for tekken checkpoints."""

from __future__ import annotations

import base64
import io
import json
import pathlib

import pytest
from PIL import Image

from bellwether.cli import main
from bellwether.inputs import oracle_inputs
from bellwether.record import sets as set_tables
from bellwether.record.fixtures import read_fixture_file
from bellwether.record.mistral import (
    PARSE_SOURCE,
    SOURCE,
    MistralCommonOracle,
    MistralRoundtripOracle,
    MistralTokensOracle,
    collapse_image_runs,
    streaming_decode,
)


def minimal_tekken_v15() -> dict:
    """A self-contained v15 tekken.json with the 256 raw byte tokens, one space+partial-UTF8 merge token for
    multi-token emoji streaming tests, all v15 special tokens, image config, and model_settings_builder."""
    specials_by_rank = {
        0: ("<unk>", True),
        1: ("<s>", True),
        2: ("</s>", True),
        3: ("[INST]", True),
        4: ("[/INST]", True),
        5: ("[AVAILABLE_TOOLS]", True),
        6: ("[/AVAILABLE_TOOLS]", True),
        7: ("[TOOL_RESULTS]", True),
        8: ("[/TOOL_RESULTS]", True),
        9: ("[TOOL_CALLS]", True),
        10: ("[IMG]", True),
        11: ("<pad>", True),
        12: ("[IMG_BREAK]", True),
        13: ("[IMG_END]", True),
        14: ("[PREFIX]", True),
        15: ("[MIDDLE]", True),
        16: ("[SUFFIX]", True),
        17: ("[SYSTEM_PROMPT]", True),
        18: ("[/SYSTEM_PROMPT]", True),
        19: ("[TOOL_CONTENT]", True),
        24: ("[AUDIO]", True),
        25: ("[BEGIN_AUDIO]", True),
        32: ("[ARGS]", True),
        33: ("[CALL_ID]", True),
        34: ("[THINK]", False),
        35: ("[/THINK]", False),
        36: ("[MODEL_SETTINGS]", True),
        37: ("[/MODEL_SETTINGS]", True),
    }
    num_special = 100
    special_tokens = [
        {
            "rank": rank,
            "token_str": specials_by_rank.get(rank, (f"<SPECIAL_{rank}>", True))[0],
            "is_control": specials_by_rank.get(rank, (f"<SPECIAL_{rank}>", True))[1],
        }
        for rank in range(num_special)
    ]
    vocab = [
        {
            "rank": b,
            "token_bytes": base64.b64encode(bytes([b])).decode("ascii"),
            "token_str": bytes([b]).decode("utf-8", errors="replace"),
        }
        for b in range(256)
    ]
    # Space + first 3 bytes of U+1F305 (🌅 = F0 9F 8C 85), exercising streaming partial UTF-8 decoding.
    vocab.append({"rank": 256, "token_bytes": base64.b64encode(b" \xf0\x9f\x8c").decode("ascii"), "token_str": None})
    return {
        "config": {
            "pattern": (
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            "num_vocab_tokens": len(vocab),
            "default_vocab_size": len(vocab) + num_special,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            },
            "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
        },
    }


def png_data_url(width: int, height: int, color: tuple[int, int, int] = (128, 64, 32)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture(scope="session")
def tiny_tekken(tmp_path_factory) -> pathlib.Path:
    directory = tmp_path_factory.mktemp("tiny-tekken")
    (directory / "tekken.json").write_text(json.dumps(minimal_tekken_v15()))
    (directory / "params.json").write_text(
        json.dumps(
            {
                "dim": 512,
                "vocab_size": 357,
                "vision_encoder": {
                    "image_token_id": 10,
                    "image_break_token_id": 12,
                    "image_end_token_id": 13,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "max_image_size": 1540,
                },
            }
        )
    )
    return directory


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"],
        },
    },
}


@pytest.mark.parametrize(
    ("request_extra", "expected_effort"),
    [
        ({}, "high"),
        ({"reasoning_effort": None}, "high"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "high"}, "high"),
        ({"reasoning_effort": "max"}, "max"),
        ({"chat_template_kwargs": {"reasoning_effort": "low"}}, "low"),
        ({"reasoning_effort": "max", "chat_template_kwargs": {"reasoning_effort": "low"}}, "max"),
    ],
)
def test_render_reasoning_effort_settings(tiny_tekken, request_extra, expected_effort):
    oracle = MistralCommonOracle(str(tiny_tekken), "local")
    rendered = oracle.render({"messages": [{"role": "user", "content": "Hi"}], **request_extra})
    assert rendered.text == (
        f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{expected_effort}"}}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )
    assert rendered.input_ids[0] == 1
    assert rendered.template_source == "mistral-common"


def test_render_rejects_unsupported_reasoning_effort_none(tiny_tekken):
    oracle = MistralCommonOracle(str(tiny_tekken), "local")
    with pytest.raises(Exception, match="reasoning_effort"):
        oracle.render({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none"})


def test_render_json_schema_system_tools_thinking_and_images(tiny_tekken):
    oracle = MistralCommonOracle(str(tiny_tekken), "local")

    # json_schema sorts top-level model setting keys before reasoning_effort.
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    rendered = oracle.render(
        {
            "messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Capital?"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}},
            "reasoning_effort": "low",
        }
    )
    assert rendered.text == (
        "<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"city": {"type": "string"}}, '
        '"required": ["city"]}, "reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Capital?[/INST]'
    )

    # Multi-turn with thinking in history, tools, tool call, and tool result (no [CALL_ID]).
    rendered_tools = oracle.render(
        {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Check Paris.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
            ],
            "tools": [WEATHER_TOOL],
        }
    )
    assert "[AVAILABLE_TOOLS]" in rendered_tools.text
    assert "[THINK]Check Paris.[/THINK][TOOL_CALLS]get_weather[ARGS]" in rendered_tools.text
    assert "[CALL_ID]" not in rendered_tools.text
    assert "</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS]" in rendered_tools.text

    # Expanded Pixtral image grids collapse to a single [IMG] placeholder at the render stage.
    img_one_row = oracle.render(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe."},
                        {"type": "image_url", "image_url": {"url": png_data_url(56, 28)}},
                    ],
                }
            ]
        }
    )
    assert "[INST][IMG]Describe.[/INST]" in img_one_row.text
    assert img_one_row.input_ids.count(10) == 1
    assert 12 not in img_one_row.input_ids and 13 not in img_one_row.input_ids

    img_two_rows = oracle.render(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe."},
                        {"type": "image_url", "image_url": {"url": png_data_url(56, 56)}},
                    ],
                }
            ]
        }
    )
    assert "[INST][IMG]Describe.[/INST]" in img_two_rows.text
    assert img_two_rows.input_ids.count(10) == 1
    assert 12 not in img_two_rows.input_ids and 13 not in img_two_rows.input_ids


def test_collapse_image_runs_and_render_multi_image_placeholders(tiny_tekken):
    # Direct token-id collapse: single-row, multi-row with [IMG_BREAK], adjacent two images, and non-run preservation.
    assert collapse_image_runs([3, 10, 10, 13, 4], 10, 12, 13) == [3, 10, 4]
    assert collapse_image_runs([3, 10, 10, 12, 10, 10, 13, 4], 10, 12, 13) == [3, 10, 4]
    assert collapse_image_runs([3, 10, 10, 13, 10, 10, 12, 10, 10, 13, 4], 10, 12, 13) == [3, 10, 10, 4]
    assert collapse_image_runs([3, 10, 13, 172, 10, 10, 12, 10, 13, 4], 10, 12, 13) == [3, 10, 172, 10, 4]
    # An unclosed [IMG] without [IMG_END] is left untouched.
    assert collapse_image_runs([3, 10, 172, 4], 10, 12, 13) == [3, 10, 172, 4]

    oracle = MistralCommonOracle(str(tiny_tekken), "local")

    # Two images (single-row 56x28 and multi-row 84x56) in one user message collapse to two [IMG] tokens.
    two_in_one = oracle.render(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare."},
                        {"type": "image_url", "image_url": {"url": png_data_url(56, 28)}},
                        {"type": "image_url", "image_url": {"url": png_data_url(84, 56)}},
                    ],
                }
            ]
        }
    )
    assert "[INST]Compare.[IMG][IMG][/INST]" in two_in_one.text
    assert two_in_one.input_ids.count(10) == 2
    assert 12 not in two_in_one.input_ids and 13 not in two_in_one.input_ids

    # Two multi-row images across separate turns collapse independently; literal marker text stays untouched.
    multi_turn = oracle.render(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Literal [IMG][IMG][IMG_END] first:"},
                        {"type": "image_url", "image_url": {"url": png_data_url(56, 56)}},
                    ],
                },
                {"role": "assistant", "content": "Noted."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Second:"},
                        {"type": "image_url", "image_url": {"url": png_data_url(84, 56)}},
                    ],
                },
            ]
        }
    )
    assert "[INST][IMG]Literal [IMG][IMG][IMG_END] first:[/INST]Noted.</s>[INST][IMG]Second:[/INST]" in multi_turn.text
    assert multi_turn.input_ids.count(10) == 2
    assert 12 not in multi_turn.input_ids and 13 not in multi_turn.input_ids


def test_render_continue_final_message_and_flag_validation(tiny_tekken):
    oracle = MistralCommonOracle(str(tiny_tekken), "local")
    cont = oracle.render(
        {
            "messages": [{"role": "user", "content": "Finish:"}, {"role": "assistant", "content": "Hello"}],
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    )
    assert cont.text.endswith("[INST]Finish:[/INST]Hello")
    assert cont.input_ids[-1] != 2

    with pytest.raises(ValueError, match="add_generation_prompt"):
        oracle.render(
            {
                "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}],
                "add_generation_prompt": True,
            }
        )


def test_tokenize_and_streaming_detokenize(tiny_tekken):
    oracle = MistralTokensOracle(str(tiny_tekken), "local")

    no_spec = oracle.tokenize({"text": "Hello", "add_special_tokens": False})
    with_spec = oracle.tokenize({"text": "Hello", "add_special_tokens": True})
    assert with_spec.ids == [1, *no_spec.ids]
    assert with_spec.pieces[0] == "<s>"

    # Streaming decode holds partial UTF-8 bytes until the completing token arrives.
    decoded = oracle.detokenize({"text": "Hi 🌅!", "add_special_tokens": False, "skip_special_tokens": True})
    assert decoded.text == "Hi 🌅!"
    assert "".join(decoded.pieces) == decoded.text
    assert decoded.pieces == ["H", "i", " ", "", "", "", "🌅", "!"]
    # A merged token carrying ASCII plus an incomplete UTF-8 prefix holds until the completing byte arrives.
    assert streaming_decode(oracle.tekken, [100 + 256, 100 + 0x85], skip_special_tokens=True) == ["", " 🌅"]

    skip_spec = oracle.detokenize({"text": "Hi", "add_special_tokens": True, "skip_special_tokens": True})
    keep_spec = oracle.detokenize({"text": "Hi", "add_special_tokens": True, "skip_special_tokens": False})
    assert skip_spec.text == "Hi" and skip_spec.pieces[0] == ""
    assert keep_spec.text == "<s>Hi" and keep_spec.pieces[0] == "<s>"
    assert "".join(keep_spec.pieces) == keep_spec.text

    # Streaming decode directly over special tokens + incomplete trailing bytes flushes cleanly.
    pieces = streaming_decode(oracle.tekken, [1, 100 + 256], skip_special_tokens=False)
    assert pieces[0] == "<s>"
    assert "".join(pieces) == oracle.tekken.decode([1, 100 + 256], special_token_policy="keep")


def test_roundtrip_parse_oracle(tiny_tekken):
    oracle = MistralRoundtripOracle(str(tiny_tekken), "local")
    assert oracle.generate_stop() == {"generate_stop_ids": [2], "generate_stop_ids_from": "tekken.json"}

    out = oracle.render_output(
        {"messages": [{"role": "user", "content": "2+2?"}]},
        {"reasoning_content": "easy", "content": "4"},
    )
    assert out.text == "[THINK]easy[/THINK]4"
    assert out.finish_reason == "stop"
    assert out.end_of_turn == {"stop_id": 2, "found_by": "turn"}
    assert "".join(out.output_pieces) == out.text

    call_out = oracle.render_output(
        {"messages": [{"role": "user", "content": "Weather?"}], "tools": [WEATHER_TOOL]},
        {
            "reasoning_content": "Check Paris.",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
        },
    )
    assert call_out.text == '[THINK]Check Paris.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    assert call_out.finish_reason == "tool_calls"
    assert call_out.tool_call_ids is None
    assert "".join(call_out.output_pieces) == call_out.text


def test_record_cli_end_to_end_for_all_four_kinds(tmp_path, tiny_tekken):
    fixtures = tmp_path / "fixtures"
    slug = tiny_tekken.name
    (fixtures / slug).mkdir(parents=True)
    inputs = oracle_inputs(str(tiny_tekken), "local")
    inputs_toml = "\n".join(f'"{k}" = "{v}"' for k, v in sorted(inputs.items()))
    (fixtures / slug / "manifest.toml").write_text(
        f'model = "{tiny_tekken}"\nrevision = "local"\ntier = 2\n\n[inputs]\n{inputs_toml}\n'
    )
    corpus = tmp_path / "corpus"
    for kind, name, row in (
        ("render", "common", {"name": "hello", "request": {"messages": [{"role": "user", "content": "Hi"}]}}),
        (
            "parse",
            "common",
            {
                "name": "reply",
                "request": {"messages": [{"role": "user", "content": "2+2?"}]},
                "message": {"reasoning_content": "easy", "content": "4"},
            },
        ),
        ("tokenize", "plain", {"name": "tok", "request": {"text": "Hi 🌅!", "add_special_tokens": False}}),
        (
            "detokenize",
            "plain",
            {"name": "detok", "request": {"text": "Hi 🌅!", "add_special_tokens": True, "skip_special_tokens": True}},
        ),
    ):
        (corpus / kind).mkdir(parents=True)
        (corpus / kind / f"{name}.jsonl").write_text(json.dumps(row) + "\n")

    for kind in ("render", "parse", "tokenize", "detokenize"):
        rc = main(
            [
                "record",
                "--model",
                str(tiny_tekken),
                "--kind",
                kind,
                "--oracle",
                "reference",
                "--fixtures",
                str(fixtures),
                "--corpus",
                str(corpus),
            ]
        )
        assert rc == 0, f"record failed for kind={kind}"

    render_line = read_fixture_file(fixtures / slug / "render" / "common.jsonl")[f"{slug}/render/hello"]
    assert render_line["reference"]["source"] == SOURCE
    assert render_line["reference"]["provenance"]["tekken_version"] == "v15"

    parse_line = read_fixture_file(fixtures / slug / "parse" / "common.jsonl")[f"{slug}/parse/reply"]
    assert parse_line["reference"]["source"] == PARSE_SOURCE
    assert parse_line["reference"]["end_of_turn"] == {"stop_id": 2, "found_by": "turn"}

    tok_line = read_fixture_file(fixtures / slug / "tokenize" / "plain.jsonl")[f"{slug}/tokenize/tok"]
    assert tok_line["reference"]["source"] == SOURCE

    detok_line = read_fixture_file(fixtures / slug / "detokenize" / "plain.jsonl")[f"{slug}/detokenize/detok"]
    assert detok_line["reference"]["source"] == SOURCE
    assert "".join(detok_line["reference"]["pieces"]) == detok_line["reference"]["text"]

    tables = set_tables.read(fixtures / slug / set_tables.FILE)
    assert tables[("parse", "common")]["generate_stop_ids"] == [2]
    assert tables[("parse", "common")]["generate_stop_ids_from"] == "tekken.json"
