import hashlib
import json
import pathlib
import re
import shutil

import pytest

from bellwether.inputs import oracle_inputs


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def checkpoint(tmp_path, tiny_model) -> pathlib.Path:
    """The tiny model with a generation config, a model config and files the oracle never reads, as a checkpoint
    ships them."""
    directory = tmp_path / "tiny-chat"
    shutil.copytree(tiny_model, directory)
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": 2, "temperature": 0.6}))
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 64}))
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / "README.md").write_text("A model card.")
    (directory / "modeling_tiny.py").write_text("raise SystemExit('never run')\n")
    return directory


def test_oracle_inputs_are_the_files_the_oracle_reads_each_with_its_sha256(checkpoint):
    inputs = oracle_inputs(str(checkpoint), "local")
    assert list(inputs) == ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert inputs[name] == sha256((checkpoint / name).read_bytes())


def test_every_tokenizer_file_and_chat_template_file_is_an_input(checkpoint):
    names = [
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
    ]
    for name in names:
        (checkpoint / name).write_text(f"{{}} {name}")
    inputs = oracle_inputs(str(checkpoint), "local")
    for name in names:
        assert inputs[name] == sha256(f"{{}} {name}".encode())


def test_a_narrowed_file_is_hashed_over_the_canonical_json_of_its_fields_absent_ones_as_null(checkpoint):
    inputs = oracle_inputs(str(checkpoint), "local")
    generation = json.dumps({"bos_token_id": None, "eos_token_id": 2, "pad_token_id": None}, sort_keys=True)
    config = json.dumps({"model_type": "qwen3", "tokenizer_class": None}, sort_keys=True)
    assert inputs["generation_config.json"] == sha256(generation.encode())
    assert inputs["config.json"] == sha256(config.encode())


def test_processor_config_json_is_an_input_only_when_it_carries_a_key_an_oracle_reads(checkpoint):
    """transformers' processor takes a ``chat_template`` key inside ``processor_config.json`` before any template file,
    so the key is an oracle input, hashed with the two keys that decide whether the processor builds, the absent ones
    as null; a ``processor_config.json`` with none of the three holds nothing an oracle reads, and the groups recorded
    before the file was fetched keep their inputs."""
    before = oracle_inputs(str(checkpoint), "local")
    (checkpoint / "processor_config.json").write_text(json.dumps({"size": 1, "image_mean": [0.5, 0.5, 0.5]}))
    assert oracle_inputs(str(checkpoint), "local") == before
    (checkpoint / "processor_config.json").write_text(json.dumps({"chat_template": "{{ messages }}", "size": 1}))
    inputs = oracle_inputs(str(checkpoint), "local")
    narrowed = {"auto_map": None, "chat_template": "{{ messages }}", "processor_class": None}
    assert inputs["processor_config.json"] == sha256(json.dumps(narrowed, sort_keys=True).encode())
    assert {k: v for k, v in inputs.items() if k != "processor_config.json"} == before


def test_processor_config_json_is_an_input_when_it_names_the_processor_class_or_its_vendor_code(checkpoint):
    """Whether transformers builds the checkpoint's processor decides whose template the render reference resolves for
    a request without tools, and ``processor_class`` and ``auto_map`` decide that: each makes the file an input, hashed
    over the three fields with the absent ones as null, so two checkpoints whose processors build differently never
    share a group."""
    before = oracle_inputs(str(checkpoint), "local")
    (checkpoint / "processor_config.json").write_text(json.dumps({"processor_class": "AcmeProcessor", "size": 1}))
    inputs = oracle_inputs(str(checkpoint), "local")
    narrowed = {"auto_map": None, "chat_template": None, "processor_class": "AcmeProcessor"}
    assert inputs["processor_config.json"] == sha256(json.dumps(narrowed, sort_keys=True).encode())
    assert {k: v for k, v in inputs.items() if k != "processor_config.json"} == before
    auto_map = {"AutoProcessor": "processing_acme.AcmeProcessor"}
    (checkpoint / "processor_config.json").write_text(json.dumps({"auto_map": auto_map, "size": 1}))
    narrowed = {"auto_map": auto_map, "chat_template": None, "processor_class": None}
    with_vendor_code = oracle_inputs(str(checkpoint), "local")["processor_config.json"]
    assert with_vendor_code == sha256(json.dumps(narrowed, sort_keys=True).encode())
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"processor_class": "AcmeProcessor", "auto_map": auto_map})
    )
    both = oracle_inputs(str(checkpoint), "local")["processor_config.json"]
    assert len({inputs["processor_config.json"], with_vendor_code, both}) == 3


def test_chat_template_json_is_hashed_over_its_template_so_its_whitespace_does_not_split_a_group(checkpoint):
    # No oracle reads the file's bytes: vLLM reads it through the processor, parsed, and takes its chat_template.
    path = checkpoint / "chat_template.json"
    path.write_text(json.dumps({"chat_template": "{{ messages }}"}))
    inputs = oracle_inputs(str(checkpoint), "local")
    assert inputs["chat_template.json"] == sha256(json.dumps({"chat_template": "{{ messages }}"}).encode())
    path.write_text(json.dumps({"chat_template": "{{ messages }}", "processor": "Acme"}, indent=2) + "\n  \n")
    assert oracle_inputs(str(checkpoint), "local") == inputs
    path.write_text(json.dumps({"chat_template": "{{ messages[0] }}"}))
    assert oracle_inputs(str(checkpoint), "local")["chat_template.json"] != inputs["chat_template.json"]


@pytest.mark.parametrize("name", ["config.json", "generation_config.json", "chat_template.json"])
@pytest.mark.parametrize("data", [b'{"eos_token_id": 2,', b"\xff\xfe not text"], ids=["not-json", "not-utf-8"])
def test_a_narrowed_file_that_does_not_parse_is_named(checkpoint, name, data):
    (checkpoint / name).write_bytes(data)
    with pytest.raises(ValueError, match=re.escape(f"{checkpoint / name}: not valid JSON: ")):
        oracle_inputs(str(checkpoint), "local")


def test_sampling_defaults_leave_the_inputs_as_they_are_and_token_ids_change_them(checkpoint):
    before = oracle_inputs(str(checkpoint), "local")
    generation = checkpoint / "generation_config.json"
    generation.write_text(json.dumps({"eos_token_id": 2, "temperature": 1.0, "top_p": 0.8}))
    assert oracle_inputs(str(checkpoint), "local") == before
    generation.write_text(json.dumps({"eos_token_id": [2, 3], "temperature": 0.6}))
    assert oracle_inputs(str(checkpoint), "local")["generation_config.json"] != before["generation_config.json"]


def test_only_the_fields_that_choose_the_tokenizer_count_in_the_model_config(checkpoint):
    before = oracle_inputs(str(checkpoint), "local")
    config = checkpoint / "config.json"
    config.write_text(json.dumps({"model_type": "qwen3", "hidden_size": 128, "architectures": ["Qwen3ForCausalLM"]}))
    assert oracle_inputs(str(checkpoint), "local") == before
    config.write_text(json.dumps({"model_type": "qwen3", "tokenizer_class": "Qwen2Tokenizer"}))
    assert oracle_inputs(str(checkpoint), "local")["config.json"] != before["config.json"]


def canonical(**fields) -> str:
    return sha256(json.dumps(fields, sort_keys=True).encode())


def test_without_a_generation_config_the_model_config_gives_the_stop_ids_text_config_included(checkpoint):
    # The end of a turn reads generation_config.json, else config.json through GenerationConfig.from_model_config,
    # which takes a value the top level leaves unset from text_config. A model type transformers does not know is read
    # as written: its class is the vendor's code, which never runs.
    (checkpoint / "generation_config.json").unlink()
    (checkpoint / "configuration_acme.py").write_text('raise RuntimeError("the vendor\'s code ran")\n')
    config = {"model_type": "acme_chat", "auto_map": {"AutoConfig": "configuration_acme.AcmeConfig"}}
    (checkpoint / "config.json").write_text(json.dumps({**config, "text_config": {"eos_token_id": 7}}))
    inputs = oracle_inputs(str(checkpoint), "local")
    assert "generation_config.json" not in inputs
    expected = canonical(
        model_type="acme_chat", tokenizer_class=None, bos_token_id=None, eos_token_id=7, pad_token_id=None
    )
    assert inputs["config.json"] == expected


def test_the_stop_ids_of_a_model_type_transformers_knows_carry_its_class_defaults(checkpoint):
    # {"model_type": "llama"} states no token ids; LlamaConfig's are bos 1 and eos 2, which from_model_config gives.
    (checkpoint / "generation_config.json").unlink()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "llama"}))
    expected = canonical(model_type="llama", tokenizer_class=None, bos_token_id=1, eos_token_id=2, pad_token_id=None)
    assert oracle_inputs(str(checkpoint), "local")["config.json"] == expected


def test_the_model_config_s_stop_ids_count_only_where_no_generation_config_gives_them(checkpoint):
    config = checkpoint / "config.json"
    before = oracle_inputs(str(checkpoint), "local")
    config.write_text(json.dumps({"model_type": "qwen3", "hidden_size": 64, "eos_token_id": 9}))
    assert oracle_inputs(str(checkpoint), "local") == before
    (checkpoint / "generation_config.json").unlink()
    without = oracle_inputs(str(checkpoint), "local")["config.json"]
    config.write_text(json.dumps({"model_type": "qwen3", "hidden_size": 64, "eos_token_id": 10}))
    assert oracle_inputs(str(checkpoint), "local")["config.json"] != without


def vendor_tokenizer(checkpoint: pathlib.Path) -> None:
    """Make the checkpoint's tokenizer class the vendor's own: tokenizer_config.json names it in ``auto_map``."""
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    config["auto_map"] = {"AutoTokenizer": ["tokenization_tiny.TinyTokenizer", None]}
    (checkpoint / "tokenizer_config.json").write_text(json.dumps(config))
    (checkpoint / "tokenization_tiny.py").write_text("from .encoding_tiny import encode\n")
    (checkpoint / "encoding_tiny.py").write_text("def encode(): ...\n")
    (checkpoint / "tiktoken.model").write_bytes(b"vocabulary")


def test_a_vendor_tokenizer_brings_every_python_file_and_vocabulary_at_the_root_into_the_inputs(checkpoint):
    # The class auto_map names may import any Python file at the root and read its own vocabulary, so the sandbox
    # that runs it must hold only files the manifest lists, each with its sha256.
    vendor_tokenizer(checkpoint)
    (checkpoint / "docs").mkdir()
    (checkpoint / "docs" / "example.py").write_text("print('not at the root')\n")
    inputs = oracle_inputs(str(checkpoint), "local")
    for name in ("tokenization_tiny.py", "encoding_tiny.py", "modeling_tiny.py", "tiktoken.model"):
        assert inputs[name] == sha256((checkpoint / name).read_bytes()), name
    assert "docs/example.py" not in inputs and "README.md" not in inputs and "model.safetensors" not in inputs
    assert list(inputs) == sorted(inputs)


def test_without_a_vendor_tokenizer_no_python_file_is_an_input(checkpoint):
    (checkpoint / "tiktoken.model").write_bytes(b"vocabulary")
    inputs = oracle_inputs(str(checkpoint), "local")
    assert not any(name.endswith(".py") or name == "tiktoken.model" for name in inputs)


def test_each_named_chat_template_is_an_input_and_nothing_else_in_their_directory(checkpoint):
    # transformers reads every additional_chat_templates/<name>.jinja, and takes tool_use when a request has tools.
    named = checkpoint / "additional_chat_templates"
    (named / "older").mkdir(parents=True)
    (named / "tool_use.jinja").write_text("{{ tools }}")
    (named / "rag.jinja").write_text("{{ documents }}")
    (named / "README.md").write_text("Notes.")
    (named / "older" / "tool_use.jinja").write_text("{{ messages }}")
    inputs = oracle_inputs(str(checkpoint), "local")
    assert [name for name in inputs if name.startswith("additional_chat_templates/")] == [
        "additional_chat_templates/rag.jinja",
        "additional_chat_templates/tool_use.jinja",
    ]
    assert inputs["additional_chat_templates/tool_use.jinja"] == sha256(b"{{ tools }}")


OLD, NEW = "1" * 40, "2" * 40


def cached(hub: pathlib.Path, files: pathlib.Path, revision: str, *, listed: list[str] | None = None) -> pathlib.Path:
    """``files`` as the Hugging Face cache holds a snapshot of acme/tiny-chat at ``revision``, with the commit's file
    list (``trees/<commit>.json``) naming ``listed``, every file of the snapshot by default; an empty ``listed`` leaves
    the list out, as a cache filled one file at a time has none."""
    repo = hub / "models--acme--tiny-chat"
    snapshot = repo / "snapshots" / revision
    shutil.copytree(files, snapshot)
    names = sorted(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file())
    if listed != []:
        listing = {name: {"size": 1, "blob_id": "0" * 40} for name in (names if listed is None else listed)}
        (repo / "trees").mkdir(exist_ok=True)
        (repo / "trees" / f"{revision}.json").write_text(json.dumps({"format_version": 1, "files": listing}))
    return snapshot


@pytest.fixture
def offline_hub(tmp_path, monkeypatch) -> pathlib.Path:
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    return tmp_path / "hub"


def test_oracle_inputs_read_the_hugging_face_cache_at_the_exact_revision(offline_hub, tiny_model):
    cached(offline_hub, tiny_model, OLD)
    newer = cached(
        offline_hub, tiny_model, NEW, listed=["chat_template.jinja", "tokenizer.json", "tokenizer_config.json"]
    )
    (newer / "chat_template.jinja").write_text("{{ messages }}")
    (offline_hub / "models--acme--tiny-chat" / "refs").mkdir()
    (offline_hub / "models--acme--tiny-chat" / "refs" / "main").write_text(NEW)

    assert oracle_inputs("acme/tiny-chat", OLD) == oracle_inputs(str(tiny_model), "local")
    assert "chat_template.jinja" in oracle_inputs("acme/tiny-chat", NEW)


def test_oracle_inputs_name_a_revision_the_offline_cache_does_not_hold(offline_hub):
    with pytest.raises(FileNotFoundError, match=f"acme/tiny-chat at {OLD}: "):
        oracle_inputs("acme/tiny-chat", OLD)


def test_offline_a_snapshot_without_the_commit_s_file_list_is_refused(offline_hub, tiny_model):
    # Filled one file at a time, the cache cannot tell a file it lacks from one the checkpoint does not ship, which
    # would drop out of the inputs unnoticed.
    cached(offline_hub, tiny_model, OLD, listed=[])
    with pytest.raises(
        FileNotFoundError, match=f"acme/tiny-chat at {OLD}: the cache holds no list of the commit's files"
    ):
        oracle_inputs("acme/tiny-chat", OLD)


@pytest.mark.parametrize("missing", ["vocab.json", "additional_chat_templates/tool_use.jinja"])
def test_offline_a_snapshot_that_lacks_a_file_the_commit_lists_is_refused(offline_hub, tiny_model, missing):
    names = ["tokenizer.json", "tokenizer_config.json", missing]
    cached(offline_hub, tiny_model, OLD, listed=names)
    with pytest.raises(FileNotFoundError, match=rf"acme/tiny-chat at {OLD}: .*incomplete.*{missing}"):
        oracle_inputs("acme/tiny-chat", OLD)


def test_offline_a_file_the_commit_does_not_list_is_one_the_checkpoint_does_not_ship(offline_hub, tiny_model):
    cached(offline_hub, tiny_model, OLD, listed=["tokenizer.json", "tokenizer_config.json", "model.safetensors"])
    assert oracle_inputs("acme/tiny-chat", OLD) == oracle_inputs(str(tiny_model), "local")


def test_mistral_tekken_checkpoint_hashes_tekken_json_and_narrowed_params_json(tmp_path):
    """A Mistral-native checkpoint that ships tekken.json and params.json without a chat template hashes tekken.json
    whole and params.json over its vocab and vision fields so model-size siblings share one group."""
    flash = tmp_path / "flash"
    nano = tmp_path / "nano"
    vision = {"image_token_id": 10, "patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540}
    tekken = json.dumps({"config": {"version": "v15"}, "vocab": [], "special_tokens": []}).encode()
    for directory, dim, layers in ((flash, 5632, 92), (nano, 3072, 72)):
        directory.mkdir()
        (directory / "tekken.json").write_bytes(tekken)
        (directory / "params.json").write_text(
            json.dumps({"dim": dim, "n_layers": layers, "vocab_size": 262144, "vision_encoder": vision})
        )
    flash_inputs = oracle_inputs(str(flash), "local")
    nano_inputs = oracle_inputs(str(nano), "local")
    assert list(flash_inputs) == ["params.json", "tekken.json"]
    assert flash_inputs == nano_inputs
    assert flash_inputs["tekken.json"] == sha256(tekken)
    expected_params = json.dumps({"multimodal": None, "vision_encoder": vision, "vocab_size": 262144}, sort_keys=True)
    assert flash_inputs["params.json"] == sha256(expected_params.encode())
    # Changing a narrowed field splits the group.
    (nano / "params.json").write_text(
        json.dumps({"dim": 3072, "n_layers": 72, "vocab_size": 131072, "vision_encoder": vision})
    )
    assert oracle_inputs(str(nano), "local")["params.json"] != flash_inputs["params.json"]


def test_checkpoint_with_chat_template_ignores_sidecar_tekken_and_params_json(checkpoint):
    """Existing Mistral checkpoints ship a chat template alongside tekken.json and params.json; their reference oracle
    is the chat template, so tekken.json and params.json stay out of their inputs."""
    before = oracle_inputs(str(checkpoint), "local")
    (checkpoint / "tekken.json").write_text("{}")
    (checkpoint / "params.json").write_text(json.dumps({"vocab_size": 262144}))
    assert oracle_inputs(str(checkpoint), "local") == before
