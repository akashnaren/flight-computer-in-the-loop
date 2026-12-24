"""Parse Stage 3 C headers into a QuantGraph for integer.py."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from quantization.graph import QuantGraph, QuantLayer
from quantization.pack import unpack_int4
from quantization.params import QuantScale


_ARRAY = re.compile(
    r"static const (?:int8_t|uint8_t|int32_t|float|int) (\w+)(?:\[(\d+)\])? = \{([^}]*)\};"
)
_SCALAR = re.compile(r"static const float (\w+) = ([^;]+);")
_DEFINE = re.compile(r"#define (\w+) (\d+)")


def _numbers(body: str, integer: bool) -> np.ndarray:
    parts = [item.strip() for item in body.split(",") if item.strip()]
    if integer:
        return np.array([int(item) for item in parts], dtype=np.int64)
    return np.array([float(item) for item in parts], dtype=np.float64)


def parse_header(path: Path) -> dict:
    text = path.read_text()
    parsed: dict = {"defines": {}, "arrays": {}, "scalars": {}}
    for name, value in _DEFINE.findall(text):
        parsed["defines"][name] = int(value)
    for name, _size, body in _ARRAY.findall(text):
        integer = not name.endswith("_scale") and name not in {
            "TCN_NORM_MEAN",
            "TCN_NORM_STD",
            "TCN_ERROR_THRESHOLD",
        }
        if name in {"TCN_DILATIONS"}:
            integer = True
        parsed["arrays"][name] = _numbers(body, integer=integer)
    for name, value in _SCALAR.findall(text):
        parsed["scalars"][name] = float(value)
    return parsed


def _layer_from_header(parsed: dict, prefix: str, pack4: bool, dilation: int, kernel: int, relu: bool, kind: str) -> QuantLayer:
    arrays = parsed["arrays"]
    if pack4:
        count_name = f"{prefix.upper()}_W_COUNT"
        count = parsed["defines"][count_name]
        weights_flat = unpack_int4(arrays[f"{prefix}_w_packed"].astype(np.uint8), count)
    else:
        weights_flat = arrays[f"{prefix}_w"].astype(np.int8)
    bias = arrays[f"{prefix}_b"].astype(np.int32)
    out_channels = int(bias.size)
    if kind == "linear":
        weights = weights_flat.reshape(out_channels, -1)
        in_channels = weights.shape[1]
        kernel = 1
    else:
        in_channels = int(weights_flat.size // (out_channels * kernel))
        weights = weights_flat.reshape(out_channels, in_channels, kernel)
    in_scale = float(arrays[f"{prefix}_in_scale"][0]) if f"{prefix}_in_scale" in arrays else parsed["scalars"][f"{prefix}_in_scale"]
    out_scale = float(arrays[f"{prefix}_out_scale"][0]) if f"{prefix}_out_scale" in arrays else parsed["scalars"][f"{prefix}_out_scale"]
    qmax = parsed["defines"]["TCN_ACT_QMAX"]
    return QuantLayer(
        weights=weights.astype(np.int8),
        bias=bias,
        weight_scales=arrays[f"{prefix}_w_scale"].astype(np.float64),
        input_scale=QuantScale(scale=in_scale, qmax=qmax),
        output_scale=QuantScale(scale=out_scale, qmax=qmax),
        dilation=dilation,
        kernel=kernel,
        multipliers=arrays[f"{prefix}_mul"].astype(np.int32),
        shifts=arrays[f"{prefix}_shift"].astype(np.int32),
        relu=relu,
        kind=kind,
    )


def graph_from_header(path: Path, pack4: bool) -> tuple[QuantGraph, np.ndarray]:
    parsed = parse_header(path)
    defines = parsed["defines"]
    dilations = tuple(int(v) for v in parsed["arrays"]["TCN_DILATIONS"])
    kernel = defines["TCN_KERNEL"]
    layers = [
        _layer_from_header(parsed, f"tcn_l{index}", pack4, dilations[index], kernel, True, "conv")
        for index in range(defines["TCN_N_LAYERS"])
    ]
    head = _layer_from_header(parsed, "tcn_head", pack4, 1, 1, False, "linear")
    graph = QuantGraph(
        n_in=defines["TCN_N_IN"],
        n_out=defines["TCN_N_OUT"],
        hidden=defines["TCN_HIDDEN"],
        kernel=kernel,
        dilations=dilations,
        window=defines["TCN_WINDOW"],
        input_scale=QuantScale(scale=parsed["scalars"]["TCN_INPUT_SCALE"], qmax=defines["TCN_ACT_QMAX"]),
        layers=layers,
        head=head,
        norm_mean=parsed["arrays"]["TCN_NORM_MEAN"].astype(np.float64),
        norm_std=parsed["arrays"]["TCN_NORM_STD"].astype(np.float64),
        act_qmax=defines["TCN_ACT_QMAX"],
        weight_qmax=defines["TCN_WEIGHT_QMAX"],
        calibration_rows=0,
    )
    thresholds = parsed["arrays"]["TCN_ERROR_THRESHOLD"].astype(np.float64)
    return graph, thresholds


def f64_payload(graph: QuantGraph) -> bytes:
    packed = np.concatenate(
        [
            np.asarray(graph.norm_mean, dtype=np.float64),
            np.asarray(graph.norm_std, dtype=np.float64),
            np.array([graph.input_scale.scale, graph.head.output_scale.scale], dtype=np.float64),
        ]
    )
    return packed.tobytes()
