"""Write the tiny embedding models and their tokenizer, which `src/embedding/onnx.rs` tests with.

Each model looks a token up in a table of two numbers per token, so that every vector can be worked
out by hand. Run it from the repository root:

    uv run --no-project --python 3.13 --with onnx==1.20.0 python \\
        crates/grafeo-engine/tests/fixtures/embedding/write_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

from onnx import TensorProto, checker, helper, save

TARGET = Path("crates/grafeo-engine/tests/fixtures/embedding")
TABLE = {
    "[PAD]": (100, 100),
    "[UNK]": (0, 0),
    "[CLS]": (1, 0),
    "[SEP]": (0, 2),
    "hello": (2, 4),
    "Amsterdam": (5, 2),
}


def write(name: str, inputs: list[str], *, pooled: bool) -> None:
    """A model of `inputs`: a vector per token, or their sum when `pooled`, over the mask if any."""
    rows = [float(number) for row in TABLE.values() for number in row]
    constants = [helper.make_tensor("table", TensorProto.FLOAT, [len(TABLE), 2], rows)]
    nodes = [helper.make_node("Gather", ["table", "input_ids"], ["tokens"])]
    if pooled:
        summed = "tokens"
        if "attention_mask" in inputs:
            summed = "kept"
            constants.append(helper.make_tensor("last", TensorProto.INT64, [1], [2]))
            nodes += [
                helper.make_node(
                    "Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT
                ),
                helper.make_node("Unsqueeze", ["mask", "last"], ["weights"]),
                helper.make_node("Mul", ["tokens", "weights"], ["kept"]),
            ]
        constants.append(helper.make_tensor("over", TensorProto.INT64, [1], [1]))
        nodes.append(
            helper.make_node("ReduceSum", [summed, "over"], ["text"], keepdims=0)
        )
    output = helper.make_tensor_value_info(
        "text" if pooled else "tokens",
        TensorProto.FLOAT,
        ["batch", 2] if pooled else ["batch", "length", 2],
    )
    graph = helper.make_graph(
        nodes,
        name,
        [
            helper.make_tensor_value_info(one, TensorProto.INT64, ["batch", "length"])
            for one in inputs
        ],
        [output],
        constants,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
        producer_name="grafeo",
    )
    checker.check_model(model, full_check=True)
    save(model, str(TARGET / f"{name}.onnx"))


write("per_token", ["attention_mask", "token_type_ids", "input_ids"], pooled=False)
write("pooled", ["input_ids", "attention_mask"], pooled=True)
write("unmasked", ["input_ids"], pooled=True)
write("positions", ["input_ids", "attention_mask", "position_ids"], pooled=False)

vocabulary = {word: number for number, word in enumerate(TABLE)}


def special(word: str) -> dict:
    return {"SpecialToken": {"id": word, "type_id": 0}}


tokenizer = {
    "version": "1.0",
    "truncation": {
        "direction": "Right",
        "max_length": 6,
        "strategy": "LongestFirst",
        "stride": 0,
    },
    "padding": {
        "strategy": {"Fixed": 8},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "[PAD]",
    },
    "added_tokens": [
        {
            "id": vocabulary[word],
            "content": word,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for word in ("[PAD]", "[UNK]", "[CLS]", "[SEP]")
    ],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [
            special("[CLS]"),
            {"Sequence": {"id": "A", "type_id": 0}},
            special("[SEP]"),
        ],
        "pair": [
            special("[CLS]"),
            {"Sequence": {"id": "A", "type_id": 0}},
            special("[SEP]"),
            {"Sequence": {"id": "B", "type_id": 1}},
            {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
        ],
        "special_tokens": {
            word: {"id": word, "ids": [vocabulary[word]], "tokens": [word]}
            for word in ("[CLS]", "[SEP]")
        },
    },
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"},
}
(TARGET / "tokenizer.json").write_text(
    json.dumps(tokenizer, indent=2) + "\n", encoding="utf-8", newline="\n"
)
