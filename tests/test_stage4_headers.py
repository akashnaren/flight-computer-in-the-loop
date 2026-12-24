from pathlib import Path

from pipeline.stage4_headers import graph_from_header


ROOT = Path(__file__).resolve().parents[1]


def test_int8_header_graph_shapes():
    graph, thresholds = graph_from_header(ROOT / "quantization" / "headers" / "tcn_int8.h", pack4=False)
    assert graph.n_in == 6
    assert graph.window == 253
    assert graph.layers[0].weights.shape == (16, 6, 5)
    assert graph.head.weights.shape == (6, 16)
    assert thresholds.shape == (6,)
    assert graph.input_scale.scale == 1.2892868354849711


def test_int4_header_unpacks_to_int8_grid():
    graph, _thresholds = graph_from_header(ROOT / "quantization" / "headers" / "tcn_int4.h", pack4=True)
    assert graph.weight_qmax == 7
    assert graph.layers[1].weights.shape == (16, 16, 5)
    assert int(graph.layers[0].weights.min()) >= -8
    assert int(graph.layers[0].weights.max()) <= 7
