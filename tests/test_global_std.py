import numpy as np

from models.global_std import fit_means_stds, predict


def test_zero_std_is_replaced_and_the_threshold_is_strict():
    values = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    labels = np.zeros((4, 1), dtype=np.uint8)
    means, stds = fit_means_stds(values, labels)

    assert float(means[0]) == 1.0
    assert float(stds[0]) == 1.0

    samples = np.array([[6.0], [6.1], [-4.0], [-4.1]], dtype=np.float32)
    alarms = predict(samples, means, stds, tol=5)

    assert alarms.ravel().tolist() == [0, 1, 0, 1]


def test_a_future_sample_does_not_change_earlier_alarms():
    train = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)
    labels = np.zeros((3, 1), dtype=np.uint8)
    means, stds = fit_means_stds(train, labels)
    test = np.array([[0.0], [100.0]], dtype=np.float32)
    original = predict(test, means, stds, tol=5)
    test[1, 0] = -100.0
    changed = predict(test, means, stds, tol=5)

    assert original[0, 0] == changed[0, 0] == 0
    assert changed[1, 0] == 1


def test_annotated_training_samples_are_left_out_of_the_mean():
    values = np.array([[0.0], [0.0], [100.0]], dtype=np.float32)
    labels = np.array([[0], [0], [1]], dtype=np.uint8)
    means, _stds = fit_means_stds(values, labels)
    assert float(means[0]) == 0.0
