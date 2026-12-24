from pathlib import Path

import numpy as np
import torch

from models.forecaster import CausalForecaster, fit_norm
from quantization.build import graph_from_model
from quantization.export_c import write_iqr_header, write_tcn_header
from quantization.footprint import peak_ram_bytes, weight_bytes_fp32, weight_bytes_int4, weight_bytes_int8
from quantization.params import INT4_QMAX, INT8_QMAX


def test_headers_and_footprint(tmp_path: Path):
    torch.manual_seed(1)
    model = CausalForecaster(n_in=2, n_out=2, hidden=4, kernel=3, dilations=(1,))
    values = np.linspace(0, 1, 40, dtype=np.float64).reshape(20, 2)
    labels = np.zeros((20, 2), dtype=np.uint8)
    norm = fit_norm(values, labels)
    fit = np.ones(20, dtype=bool)
    graph = graph_from_model(
        model, norm, values, labels, window=5, fit_mask=fit, act_qmax=INT8_QMAX, weight_qmax=INT8_QMAX
    )
    header = tmp_path / "tcn_int8.h"
    write_tcn_header(header, graph, np.array([0.1, 0.2]), post_k=3, post_extend=10, pack4=False)
    text = header.read_text()
    assert "TCN_WINDOW 5" in text
    assert "tcn_l0_w" in text
    assert "TCN_ERROR_THRESHOLD" in text
    iqr = tmp_path / "trailing_iqr.h"
    write_iqr_header(iqr, window=20160, alpha=6.0, beta=6.0, post_k=1, post_extend=2, n_channels=6)
    iqr_text = iqr.read_text()
    assert "IQR_WINDOW 20160" in iqr_text
    assert "IQR_VALUE_SCALE 1000000" in iqr_text
    assert weight_bytes_fp32(model) == sum(p.numel() for p in model.parameters()) * 4
    assert weight_bytes_int8(graph) < weight_bytes_fp32(model)
    graph4 = graph_from_model(
        model, norm, values, labels, window=5, fit_mask=fit, act_qmax=INT8_QMAX, weight_qmax=INT4_QMAX
    )
    assert weight_bytes_int4(graph4) < weight_bytes_int8(graph)
    ram = peak_ram_bytes(graph)
    assert ram["peak"] == ram["input_window"] + ram["activations"] + ram["accumulators"] + ram["head"]
    packed = tmp_path / "tcn_int4.h"
    write_tcn_header(packed, graph4, np.array([0.1, 0.2]), post_k=3, post_extend=10, pack4=True)
    assert "tcn_l0_w_packed" in packed.read_text()
