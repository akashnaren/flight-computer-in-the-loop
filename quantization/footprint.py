"""Parameter count, weight bytes, and peak activation RAM."""

from __future__ import annotations

from models.forecaster import CausalForecaster, parameter_count
from quantization.graph import QuantGraph
from quantization.pack import pack_int4


def weight_bytes_fp32(model: CausalForecaster) -> int:
    return int(parameter_count(model) * 4)


def weight_bytes_int8(graph: QuantGraph) -> int:
    total = 0
    for layer in list(graph.layers) + [graph.head]:
        total += int(layer.weights.size)  # int8 codes
        total += int(layer.bias.size * 4)  # int32 bias
    return total


def weight_bytes_int4(graph: QuantGraph) -> int:
    total = 0
    for layer in list(graph.layers) + [graph.head]:
        total += int(pack_int4(layer.weights).size)
        total += int(layer.bias.size * 4)
    return total


def peak_ram_bytes(graph: QuantGraph) -> dict[str, int]:
    """Streaming buffers a C kernel needs for one window.

    Input window is int8. Each conv keeps the int8 activation sequence
    of length ``window`` and an int32 accumulator row. The head is one
    int8 vector. Scales live in flash with the weights and are not RAM.
    """
    window = graph.window
    n_in = graph.n_in
    hidden = graph.hidden
    n_out = graph.n_out
    input_bytes = window * n_in * 1
    # Two activation buffers (in and out) of the widest tensor.
    act_bytes = 2 * window * hidden * 1
    acc_bytes = hidden * 4
    head_bytes = n_out * 1
    peak = input_bytes + act_bytes + acc_bytes + head_bytes
    return {
        "input_window": input_bytes,
        "activations": act_bytes,
        "accumulators": acc_bytes,
        "head": head_bytes,
        "peak": peak,
    }
