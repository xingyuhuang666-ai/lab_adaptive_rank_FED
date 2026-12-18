import math
import unittest

import torch

from adaptive_uplink import FeedbackConfig, LayerFeedback, decode_update, encode_update, feedback_step


class AdaptiveUplinkTests(unittest.TestCase):
    def setUp(self):
        self.delta = torch.diag(torch.tensor([4, 2, 1, 0, 0, 0, 0, 0], dtype=torch.float64))
        self.config = FeedbackConfig()

    def test_rank_boundary_and_wire_size(self):
        for threshold, expected in ((0.90, 2), (20 / 21, 2), (0.96, 3)):
            with self.subTest(threshold=threshold):
                payload, rank = encode_update(self.delta, threshold)
                self.assertEqual(rank, expected)
                decoded = decode_update(payload, self.delta)
                expected_update = self.delta.clone()
                if expected == 2:
                    expected_update[2, 2] = 0
                torch.testing.assert_close(decoded, expected_update)

        payload, rank = encode_update(self.delta.float(), 0.90)
        self.assertEqual((rank, len(payload)), (2, 133))
        dense, dense_rank = encode_update(self.delta.float(), None)
        self.assertEqual((dense_rank, len(dense)), (None, 257))

    def test_exact_energy_boundary_with_rounding(self):
        cases = (
            (torch.float32, [15, 6, 5, 2], 2, 133),
            (torch.float64, [3, 1, 0, 0], 1, 133),
        )
        for dtype, spectrum, expected_rank, expected_bytes in cases:
            with self.subTest(dtype=dtype):
                delta = torch.diag(torch.tensor(spectrum + [0] * 4, dtype=dtype))
                payload, rank = encode_update(delta, 0.90)
                self.assertEqual((rank, len(payload)), (expected_rank, expected_bytes))
                truncated = delta.clone()
                truncated[expected_rank:, expected_rank:] = 0
                torch.testing.assert_close(decode_update(payload, delta), truncated)

                just_above = math.nextafter(0.90, 1.0)
                _, rank = encode_update(delta, just_above)
                self.assertEqual(rank, expected_rank + 1)

    def test_energy_boundary_with_large_and_small_singular_values(self):
        for exponent in (-900, 900):
            with self.subTest(exponent=exponent):
                spectrum = torch.tensor([3, 1] + [0] * 6, dtype=torch.float64)
                delta = torch.diag(spectrum * math.ldexp(1.0, exponent))
                payload, rank = encode_update(delta, 0.90)
                self.assertEqual((rank, len(payload)), (1, 133))

    def test_full_energy_keeps_small_nonzero_singular_value(self):
        delta = torch.diag(torch.tensor([1.0, 1e-10] + [0] * 6, dtype=torch.float64))
        payload, rank = encode_update(delta, 1.0)
        self.assertEqual(rank, 2)
        torch.testing.assert_close(decode_update(payload, delta), delta, atol=0, rtol=0)

    def test_fallback_at_equal_encoded_length(self):
        delta = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        payload, state, stats = feedback_step(delta, None, self.config)
        self.assertEqual(stats["candidate_rank"], 1)
        self.assertEqual(stats["encoding"], "dense")
        self.assertEqual(stats["uplink_bytes"], 25)
        torch.testing.assert_close(decode_update(payload, delta), delta)
        torch.testing.assert_close(state.residual, torch.zeros_like(delta))

    def test_cross_participation_feedback(self):
        _, first, stats = feedback_step(self.delta, None, self.config)
        q = 1 / (math.sqrt(21) + 1)
        self.assertEqual(first.participations, 1)
        self.assertEqual(stats["residual_trend"], 0)
        self.assertAlmostEqual(first.residual.norm().item(), 1)
        self.assertAlmostEqual(stats["relative_residual"], q)
        self.assertAlmostEqual(first.threshold, 0.889564392373896)

        zero = torch.zeros_like(self.delta)
        payload, other, other_stats = feedback_step(zero, None, self.config)
        self.assertEqual(other_stats["encoding"], "zero")
        self.assertEqual((other_stats["candidate_rank"], len(payload)), (0, 1))
        torch.testing.assert_close(decode_update(payload, zero), zero)
        self.assertEqual(other.threshold, self.config.tau_min)

        _, second, stats = feedback_step(self.delta, first, self.config)
        self.assertEqual(second.participations, 2)
        self.assertEqual(stats["energy_threshold"], first.threshold)
        self.assertEqual(stats["candidate_rank"], 3)
        torch.testing.assert_close(second.residual, zero)
        self.assertAlmostEqual(second.threshold, 0.862695074661727)
        self.assertAlmostEqual(first.residual.norm().item(), 1)
        self.assertEqual(other.participations, 1)

    def test_linear_override_and_trend_ablation(self):
        _, first, _ = feedback_step(self.delta, None, self.config, threshold=0.90)
        _, second, stats = feedback_step(self.delta, first, self.config, threshold=0.96)
        _, ablation, ablation_stats = feedback_step(
            self.delta, first, FeedbackConfig(gamma=0), threshold=0.96
        )
        self.assertEqual(stats["energy_threshold"], 0.96)
        self.assertEqual(stats["candidate_rank"], 3)
        self.assertAlmostEqual(ablation_stats["smoothed_residual"], stats["smoothed_residual"])
        self.assertAlmostEqual(second.threshold - ablation.threshold, self.config.gamma * stats["residual_trend"])

        prior = LayerFeedback(torch.zeros_like(self.delta), 1.0, self.config.tau0, 1)
        _, clipped, _ = feedback_step(torch.zeros_like(self.delta), prior, self.config)
        self.assertEqual(clipped.threshold, self.config.tau_max)

    def test_reshape_and_dense_bypass(self):
        delta = self.delta.reshape(8, 2, 4).transpose(1, 2)
        payload, rank = encode_update(delta, 1)
        self.assertEqual(rank, 3)
        torch.testing.assert_close(decode_update(payload, delta), delta)
        bias = torch.zeros(8)
        dense, rank = encode_update(bias, 0.90, compressible=False)
        self.assertEqual((rank, len(dense)), (None, 33))
        torch.testing.assert_close(decode_update(dense, bias), bias)

    def test_reject_truncated_payload(self):
        payload, _ = encode_update(self.delta, 0.90)
        with self.assertRaisesRegex(ValueError, "payload length"):
            decode_update(payload[:-1], self.delta)
