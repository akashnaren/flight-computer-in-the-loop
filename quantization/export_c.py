"""Write C headers for stage 4 integer inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from quantization.graph import QuantGraph, QuantLayer
from quantization.pack import pack_int4


def _c_array(name: str, values: np.ndarray, ctype: str) -> str:
    flat = np.asarray(values).reshape(-1)
    body = ", ".join(str(int(v)) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{ {body} }};\n"


def _c_f32(name: str, values: np.ndarray) -> str:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    body = ", ".join(repr(float(v)) for v in flat)
    return f"static const float {name}[{flat.size}] = {{ {body} }};\n"


def _layer_block(prefix: str, layer: QuantLayer, pack4: bool) -> str:
    lines = [f"/* {prefix} {layer.kind} dilation {layer.dilation} relu {int(layer.relu)} */\n"]
    if pack4:
        packed = pack_int4(layer.weights)
        lines.append(_c_array(f"{prefix}_w_packed", packed, "uint8_t"))
        lines.append(f"#define {prefix.upper()}_W_COUNT {layer.weights.size}\n")
    else:
        lines.append(_c_array(f"{prefix}_w", layer.weights, "int8_t"))
    lines.append(_c_array(f"{prefix}_b", layer.bias, "int32_t"))
    lines.append(_c_array(f"{prefix}_mul", layer.multipliers, "int32_t"))
    lines.append(_c_array(f"{prefix}_shift", layer.shifts, "int32_t"))
    lines.append(_c_f32(f"{prefix}_w_scale", layer.weight_scales))
    lines.append(f"static const float {prefix}_in_scale = {layer.input_scale.scale!r};\n")
    lines.append(f"static const float {prefix}_out_scale = {layer.output_scale.scale!r};\n")
    return "".join(lines)


def write_tcn_header(path: Path, graph: QuantGraph, thresholds: np.ndarray, post_k: int, post_extend: int, pack4: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = path.name.replace(".", "_").upper()
    parts = [
        f"#ifndef {guard}\n#define {guard}\n\n#include <stdint.h>\n\n",
        f"#define TCN_N_IN {graph.n_in}\n",
        f"#define TCN_N_OUT {graph.n_out}\n",
        f"#define TCN_HIDDEN {graph.hidden}\n",
        f"#define TCN_KERNEL {graph.kernel}\n",
        f"#define TCN_WINDOW {graph.window}\n",
        f"#define TCN_N_LAYERS {len(graph.layers)}\n",
        f"#define TCN_ACT_QMAX {graph.act_qmax}\n",
        f"#define TCN_WEIGHT_QMAX {graph.weight_qmax}\n",
        f"#define TCN_POST_K {int(post_k)}\n",
        f"#define TCN_POST_EXTEND {int(post_extend)}\n",
        f"static const int TCN_DILATIONS[{len(graph.dilations)}] = {{ {', '.join(str(d) for d in graph.dilations)} }};\n",
        _c_f32("TCN_NORM_MEAN", graph.norm_mean),
        _c_f32("TCN_NORM_STD", graph.norm_std),
        _c_f32("TCN_ERROR_THRESHOLD", thresholds),
        f"static const float TCN_INPUT_SCALE = {graph.input_scale.scale!r};\n",
        f"static const float TCN_HEAD_SCALE = {graph.head.output_scale.scale!r};\n\n",
    ]
    for index, layer in enumerate(graph.layers):
        parts.append(_layer_block(f"tcn_l{index}", layer, pack4))
        parts.append("\n")
    parts.append(_layer_block("tcn_head", graph.head, pack4))
    parts.append(f"\n#endif /* {guard} */\n")
    path.write_text("".join(parts))


def write_iqr_header(
    path: Path,
    window: int,
    alpha: float,
    beta: float,
    post_k: int,
    post_extend: int,
    n_channels: int,
    scale: int = 1_000_000,
) -> None:
    """Integer-friendly trailing IQR parameters.

    Channel samples are stored as ``round(value * scale)`` in int32.
    Quartiles of a 20160-sample window fit in int32 at this scale for
    Mission 1 lightweight values, which sit near 1.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = path.name.replace(".", "_").upper()
    text = (
        f"#ifndef {guard}\n#define {guard}\n\n#include <stdint.h>\n\n"
        f"#define IQR_WINDOW {int(window)}\n"
        f"#define IQR_N_CHANNELS {int(n_channels)}\n"
        f"#define IQR_POST_K {int(post_k)}\n"
        f"#define IQR_POST_EXTEND {int(post_extend)}\n"
        f"#define IQR_VALUE_SCALE {int(scale)}\n"
        f"#define IQR_SCOPE_SUM 1\n"
        f"static const int32_t IQR_ALPHA_NUM = {int(round(alpha * 1000))};\n"
        f"static const int32_t IQR_BETA_NUM = {int(round(beta * 1000))};\n"
        f"static const int32_t IQR_ALPHA_DEN = 1000;\n"
        f"/* Fence: sample < Q1 - beta * IQR or sample > Q3 + alpha * IQR. */\n"
        f"/* Quartiles use the same linear rank as numpy.quantile on the trailing window. */\n"
        f"\n#endif /* {guard} */\n"
    )
    path.write_text(text)
