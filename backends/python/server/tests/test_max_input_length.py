import ast
import inspect
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Type, Union

import pytest
import torch

MODELS_DIR = Path(__file__).parents[1] / "text_embeddings_server/models"


def extract_node(filename, node_type, name):
    tree = ast.parse((MODELS_DIR / filename).read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, node_type) and node.name == name
    )


def exec_node(node, namespace):
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(MODELS_DIR), "exec"), namespace)
    return namespace


class FakeBaseModel:
    def __init__(self, model=None, dtype=None, device=None):
        self.model = model


def test_create_model_forwards_max_input_length():
    captured = {}

    class StubModel:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    node = extract_node("__init__.py", ast.FunctionDef, "create_model")
    namespace = exec_node(
        node,
        {
            "Optional": Optional,
            "TRUST_REMOTE_CODE": False,
            "wrap_model_if_hpu": lambda handle, device: handle,
        },
    )
    namespace["create_model"](
        StubModel, Path("unused"), torch.device("cpu"), torch.float32, "cls", 4242
    )
    assert captured["max_input_length"] == 4242


def test_get_model_forwards_max_input_length():
    captured = {}
    config = SimpleNamespace(
        model_type="bert",
        position_embedding_type="relative_key",
        architectures=["BertModel"],
    )

    def fake_create_model(model, *args, **kwargs):
        captured.update(kwargs)
        return model

    node = extract_node("__init__.py", ast.FunctionDef, "get_model")
    namespace = exec_node(
        node,
        {
            "Path": Path,
            "Optional": Optional,
            "torch": torch,
            "AutoConfig": SimpleNamespace(from_pretrained=lambda *a, **k: config),
            "get_device": lambda: SimpleNamespace(type="cpu"),
            "use_ipex": lambda: False,
            "FLASH_ATTENTION": True,
            "TRUST_REMOTE_CODE": False,
            "logger": SimpleNamespace(info=lambda *args: None),
            "FlashBert": "flash",
            "DefaultModel": "default",
            "create_model": fake_create_model,
        },
    )
    result = namespace["get_model"](
        Path("unused"), "float32", "cls", max_input_length=999
    )
    assert result == "default"
    assert captured["max_input_length"] == 999


def make_default_model_class(config=None):
    if config is None:
        config = SimpleNamespace(model_type="bert", hidden_size=8)

    class FakeModel:
        def __init__(self):
            self.config = config

        def to(self, *args, **kwargs):
            return self

        def forward(self, input_ids=None, position_ids=None, token_type_ids=None):
            pass

    node = extract_node("default_model.py", ast.ClassDef, "DefaultModel")
    namespace = exec_node(
        node,
        {
            "Path": Path,
            "Type": Type,
            "List": List,
            "Optional": Optional,
            "torch": torch,
            "inspect": inspect,
            "AutoModel": SimpleNamespace(
                from_pretrained=lambda *a, **k: FakeModel()
            ),
            "DefaultPooling": lambda hidden_size, pooling_mode=None: object(),
            "Model": FakeBaseModel,
            "PaddedBatch": object,
            "Embedding": object,
            "Score": object,
            "tracer": SimpleNamespace(
                start_as_current_span=lambda *a, **k: (lambda fn: fn)
            ),
        },
    )
    return namespace["DefaultModel"]


def test_default_model_override_skips_config_fields():
    model_class = make_default_model_class()
    model = model_class(
        Path("unused"), torch.device("cpu"), torch.float32, max_input_length=777
    )
    assert model.max_input_length == 777

    with pytest.raises(AttributeError):
        model_class(Path("unused"), torch.device("cpu"), torch.float32)


def test_default_model_roberta_override_skips_position_offset():
    model_class = make_default_model_class(
        SimpleNamespace(
            model_type="roberta",
            hidden_size=8,
            pad_token_id=1,
            max_position_embeddings=512,
        )
    )
    model = model_class(
        Path("unused"), torch.device("cpu"), torch.float32, max_input_length=777
    )
    assert model.max_input_length == 777

    model = model_class(Path("unused"), torch.device("cpu"), torch.float32)
    assert model.max_input_length == 510


def test_flash_bert_override_skips_config_fields():
    class StubFlashModel:
        def __init__(self, *args, **kwargs):
            pass

    node = extract_node("flash_bert.py", ast.ClassDef, "FlashBert")
    namespace = exec_node(
        node,
        {
            "Path": Path,
            "Type": Type,
            "List": List,
            "Union": Union,
            "Optional": Optional,
            "torch": torch,
            "BertConfig": SimpleNamespace(
                from_pretrained=lambda *a, **k: SimpleNamespace(hidden_size=8)
            ),
            "safe_open": lambda *a, **k: nullcontext(object()),
            "FlashBertModel": StubFlashModel,
            "is_rocm": lambda: False,
            "Model": FakeBaseModel,
            "FlashBatch": object,
            "PaddedBatch": object,
            "Embedding": object,
            "tracer": SimpleNamespace(
                start_as_current_span=lambda *a, **k: (lambda fn: fn)
            ),
        },
    )
    model = namespace["FlashBert"](
        Path("unused"), torch.device("cpu"), torch.float32, max_input_length=555
    )
    assert model.max_input_length == 555
