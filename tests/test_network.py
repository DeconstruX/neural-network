from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuralnet.data import one_hot, scale_pixels
from neuralnet.network import NeuralNetwork, sigmoid


class SigmoidTest(unittest.TestCase):
    def test_bounds_and_midpoint(self) -> None:
        self.assertAlmostEqual(float(sigmoid(0.0)), 0.5)
        values = sigmoid(np.linspace(-30, 30, 200))
        self.assertTrue(np.all((values > 0) & (values < 1)))
        extreme = sigmoid(np.array([-1e6, 1e6]))
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertTrue(np.all((extreme >= 0) & (extreme <= 1)))

    def test_monotonic(self) -> None:
        values = sigmoid(np.linspace(-8, 8, 100))
        self.assertTrue(np.all(np.diff(values) > 0))


class ForwardTest(unittest.TestCase):
    def test_forward_matches_manual_computation(self) -> None:
        net = NeuralNetwork(2, 2, 1, seed=3)
        net.w1 = np.array([[0.5, -0.5], [0.25, 0.75]])
        net.b1 = np.array([0.1, -0.2])
        net.w2 = np.array([[1.0, -1.0]])
        net.b2 = np.array([0.05])
        x = np.array([0.4, 0.9])
        hidden, output = net.forward(x)
        expected_hidden = sigmoid(np.array([0.4 * 0.5 - 0.9 * 0.5 + 0.1, 0.4 * 0.25 + 0.9 * 0.75 - 0.2]))
        expected_output = sigmoid(np.array([expected_hidden[0] - expected_hidden[1] + 0.05]))
        np.testing.assert_allclose(hidden, expected_hidden)
        np.testing.assert_allclose(output, expected_output)

    def test_shapes_and_rejects_bad_input(self) -> None:
        net = NeuralNetwork(4, 3, 2, seed=0)
        x = np.full((5, 4), 0.5)
        hidden, output = net.forward_batch(x)
        self.assertEqual(hidden.shape, (5, 3))
        self.assertEqual(output.shape, (5, 2))
        with self.assertRaises(ValueError):
            net.forward(np.zeros(3))

    def test_default_parameter_count(self) -> None:
        net = NeuralNetwork(784, 100, 10)
        self.assertEqual(net.n_params, 79_510)


class GradientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.net = NeuralNetwork(3, 4, 2, learning_rate=0.1, seed=7)
        self.x = np.array([0.2, 0.5, 0.9])
        self.y = np.array([0.01, 0.99])

    def test_gradients_match_finite_differences(self) -> None:
        analytic = self.net.gradients(self.x, self.y)
        eps = 1e-6
        for name in ("w1", "b1", "w2", "b2"):
            param = getattr(self.net, name)
            numeric = np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                original = param[idx]
                param[idx] = original + eps
                plus = self.net.loss(self.x, self.y)
                param[idx] = original - eps
                minus = self.net.loss(self.x, self.y)
                param[idx] = original
                numeric[idx] = (plus - minus) / (2 * eps)
            np.testing.assert_allclose(
                analytic[name], numeric, rtol=1e-5, atol=1e-7, err_msg=name
            )

    def test_one_step_lowers_loss(self) -> None:
        before = self.net.loss(self.x, self.y)
        self.net.train(self.x, self.y)
        after = self.net.loss(self.x, self.y)
        self.assertLess(after, before)

    def test_batch_step_is_mean_of_sample_gradients(self) -> None:
        rng = np.random.default_rng(0)
        xs = rng.random((4, 3))
        ys = np.array([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99]])
        mean_w1 = sum(self.net.gradients(x, y)["w1"] for x, y in zip(xs, ys)) / 4
        mean_b2 = sum(self.net.gradients(x, y)["b2"] for x, y in zip(xs, ys)) / 4
        w1_before = self.net.w1.copy()
        b2_before = self.net.b2.copy()
        self.net.train_batch(xs, ys)
        np.testing.assert_allclose(self.net.w1, w1_before - self.net.lr * mean_w1)
        np.testing.assert_allclose(self.net.b2, b2_before - self.net.lr * mean_b2)


class LearningTest(unittest.TestCase):
    def test_xor(self) -> None:
        net = NeuralNetwork(2, 4, 1, learning_rate=0.5, seed=4)
        xs = np.array([[0.01, 0.01], [0.01, 0.99], [0.99, 0.01], [0.99, 0.99]])
        ys = np.array([[0.01], [0.99], [0.99], [0.01]])
        for step in range(8000):
            i = step % 4
            net.train(xs[i], ys[i])
        outputs = np.array([net.query(x)[0] for x in xs])
        self.assertLess(outputs[0], 0.2)
        self.assertGreater(outputs[1], 0.8)
        self.assertGreater(outputs[2], 0.8)
        self.assertLess(outputs[3], 0.2)

    def test_save_and_load_roundtrip(self) -> None:
        net = NeuralNetwork(5, 3, 2, learning_rate=0.05, seed=11)
        x = np.linspace(0.1, 0.9, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            net.save(path)
            loaded = NeuralNetwork.load(path)
        self.assertEqual(loaded.lr, net.lr)
        np.testing.assert_array_equal(loaded.w1, net.w1)
        np.testing.assert_allclose(loaded.query(x), net.query(x))


class PreprocessTest(unittest.TestCase):
    def test_scale_pixels(self) -> None:
        scaled = scale_pixels(np.array([0, 255], dtype=np.uint8))
        self.assertAlmostEqual(scaled[0], 0.01)
        self.assertAlmostEqual(scaled[1], 1.0)

    def test_one_hot(self) -> None:
        targets = one_hot(np.array([3, 0]))
        self.assertEqual(targets.shape, (2, 10))
        self.assertAlmostEqual(targets[0, 3], 0.99)
        self.assertAlmostEqual(targets[0, 2], 0.01)
        self.assertAlmostEqual(targets[1, 0], 0.99)


if __name__ == "__main__":
    unittest.main()
