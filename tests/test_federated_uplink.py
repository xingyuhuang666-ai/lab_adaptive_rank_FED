import unittest
from types import SimpleNamespace

import torch

from federated_uplink import StudentUplink, scheduled_threshold


def configuration(policy):
    return SimpleNamespace(uplink_policy=policy, epochs=3, tmin=0.90, tmax=0.98,
                           adaptive_tau0=0.90, adaptive_tau_min=0.80, adaptive_tau_max=0.99,
                           adaptive_target=0.20, adaptive_beta=0.80, adaptive_eta=0.50,
                           adaptive_gamma=0.25, adaptive_eps=1e-12)


class StudentUplinkTest(unittest.TestCase):
    def test_equal_weight_uses_only_participating_clients(self):
        uplink = StudentUplink(configuration('dense'))
        transfer = uplink.begin(1, {'bias': torch.tensor([10.0])}, [0, 3], 0.90)
        transfer.submit(0, {'bias': torch.tensor([11.0])})
        with self.assertRaises(RuntimeError):
            transfer.finish()
        with self.assertRaises(ValueError):
            transfer.submit(0, {'bias': torch.tensor([11.0])})
        transfer.submit(3, {'bias': torch.tensor([13.0])})
        result, stats = transfer.finish()
        self.assertEqual(result['bias'].item(), 12.0)
        self.assertEqual(stats['uplink_payload_bytes'], 10)
        self.assertEqual(stats['cumulative_uplink_bytes'], 10)
        self.assertEqual(stats['downlink_tensor_bytes'], 8)

    def test_scheduled_threshold_matches_the_next_participation_and_checkpoint(self):
        schedule = [[0, 1], [1], [0, 1, 2]]
        delta = torch.diag(torch.tensor([4, 2, 1, 0, 0, 0, 0, 0], dtype=torch.float64))
        snapshot = {'weight': torch.zeros_like(delta)}
        tensor_bytes = delta.numel() * delta.element_size()

        for policy, expected_next in (('linear', 0.98), ('fixed', 0.90)):
            with self.subTest(policy=policy):
                args = configuration(policy)
                uplink = StudentUplink(args)
                uplink.set_participation_schedule(schedule)
                reports = []
                for number, clients in enumerate(schedule, start=1):
                    threshold = scheduled_threshold(args, number)
                    transfer = uplink.begin(number, snapshot, clients, threshold)
                    for client in clients:
                        transfer.submit(client, {'weight': delta})
                    _, stats = transfer.finish()
                    reports.append(transfer.layers)
                    self.assertEqual(stats['downlink_tensor_bytes'], len(clients) * tensor_bytes)
                    checkpoint = uplink.checkpoint()
                    self.assertEqual(checkpoint['participation_schedule'], schedule)
                    for layer in transfer.layers:
                        saved = checkpoint['feedback'][layer['client_id']]['weight']
                        self.assertEqual(saved['threshold'], layer['next_threshold'])
                    if number == 1:
                        self.assertEqual(reports[0][0]['next_participation_round'], 3)
                        self.assertEqual(reports[0][0]['next_threshold'], expected_next)
                        self.assertEqual(reports[0][1]['next_participation_round'], 2)
                        self.assertEqual(reports[0][1]['next_threshold'], scheduled_threshold(args, 2))

                self.assertEqual(reports[2][0]['energy_threshold'], expected_next)
                self.assertEqual(reports[2][0]['participation'], 2)
                self.assertIsNone(reports[2][0]['next_threshold'])
                self.assertIsNone(reports[2][0]['next_participation_round'])

    def test_absent_client_reuses_own_feedback_when_it_returns(self):
        uplink = StudentUplink(configuration('adaptive'))
        uplink.set_participation_schedule([[0], [1], [0]])
        delta = torch.diag(torch.tensor([4, 2, 1, 0, 0, 0, 0, 0], dtype=torch.float64))
        snapshot = {'weight': torch.zeros_like(delta), 'other': torch.zeros_like(delta)}
        first = uplink.begin(1, snapshot, [0], 0.90)
        first.submit(0, {'weight': delta, 'other': snapshot['other']})
        first.finish()
        previous = uplink.feedback[0]['weight']
        self.assertEqual(first.layers[0]['next_participation_round'], 3)
        self.assertAlmostEqual(previous.threshold, 0.889564392373896)
        self.assertEqual(uplink.feedback[0]['other'].threshold, 0.80)

        second = uplink.begin(2, snapshot, [1], 0.94)
        second.submit(1, snapshot)
        second.finish()
        self.assertIs(uplink.feedback[0]['weight'], previous)
        self.assertEqual(uplink.feedback[1]['weight'].threshold, 0.80)

        third = uplink.begin(3, snapshot, [0], 0.98)
        third.submit(0, {'weight': delta, 'other': snapshot['other']})
        _, stats = third.finish()
        self.assertEqual(third.layers[0]['participation'], 2)
        self.assertEqual(third.layers[0]['candidate_rank'], 3)
        self.assertAlmostEqual(third.layers[0]['energy_threshold'], previous.threshold)
        self.assertAlmostEqual(uplink.feedback[0]['weight'].threshold, 0.862695074661727)
        self.assertIsNone(third.layers[0]['next_participation_round'])
        self.assertAlmostEqual(third.layers[0]['next_threshold'], uplink.feedback[0]['weight'].threshold)
        self.assertEqual(stats['cumulative_uplink_bytes'],
                         sum(layer['uplink_bytes'] for step in (first, second, third) for layer in step.layers))


if __name__ == '__main__':
    unittest.main()
