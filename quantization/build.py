"""Build a QuantGraph from a trained CausalForecaster and calibration peaks."""

from __future__ import annotations

import numpy as np

from models.forecaster import CausalForecaster, NormStats
from quantization.calibrate import collect_peaks, scales_from_peaks
from quantization.graph import QuantGraph, make_layer
from quantization.params import INT8_QMAX


def graph_from_model(
    model: CausalForecaster,
    norm: NormStats,
    values: np.ndarray,
    labels: np.ndarray,
    window: int,
    fit_mask: np.ndarray,
    act_qmax: int = INT8_QMAX,
    weight_qmax: int = INT8_QMAX,
    dilations: tuple[int, ...] | None = None,
    seed: int = 0,
) -> QuantGraph:
    peaks = collect_peaks(model, values, labels, norm, window, fit_mask, seed=seed)
    scales = scales_from_peaks(peaks, len(model.layers), act_qmax)
    if dilations is None:
        dilations = tuple(int(layer.conv.dilation[0]) for layer in model.layers)
    layers = []
    input_scale = scales["input"]
    previous = input_scale
    kernel = int(model.layers[0].conv.kernel_size[0])
    for index, module in enumerate(model.layers):
        weight = module.conv.weight.detach().cpu().numpy()
        bias = module.conv.bias.detach().cpu().numpy()
        output_scale = scales[f"layer{index}"]
        layers.append(
            make_layer(
                weight,
                bias,
                previous,
                output_scale,
                weight_qmax,
                int(module.conv.dilation[0]),
                kernel,
                True,
                "conv",
            )
        )
        previous = output_scale
    head_w = model.head.weight.detach().cpu().numpy()
    head_b = model.head.bias.detach().cpu().numpy()
    head = make_layer(
        head_w,
        head_b,
        previous,
        scales["head"],
        weight_qmax,
        1,
        1,
        False,
        "linear",
    )
    return QuantGraph(
        n_in=model.n_in,
        n_out=model.n_out,
        hidden=int(model.layers[0].conv.out_channels),
        kernel=kernel,
        dilations=dilations,
        window=window,
        input_scale=input_scale,
        layers=layers,
        head=head,
        norm_mean=np.asarray(norm.mean, dtype=np.float64),
        norm_std=np.asarray(norm.std, dtype=np.float64),
        act_qmax=act_qmax,
        weight_qmax=weight_qmax,
        calibration_rows=int(peaks["n_windows"]),
        extras={"peaks": peaks},
    )
