import threading
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from office_training import client_devices, train_epoch


class ClientDeviceTests(unittest.TestCase):
    def test_cpu_uses_four_cpu_clients(self):
        args = SimpleNamespace(enable_gpu=False, gpu_count=1)
        self.assertEqual(client_devices(args), [torch.device("cpu")] * 4)

    def test_cpu_rejects_dual_gpu_count(self):
        args = SimpleNamespace(enable_gpu=False, gpu_count=2)
        with self.assertRaisesRegex(ValueError, "requires --enable_gpu true"):
            client_devices(args)

    def test_cuda_maps_four_clients_to_visible_devices(self):
        with ExitStack() as mocks:
            mocks.enter_context(patch("office_training.torch.cuda.is_available", return_value=True))
            mocks.enter_context(patch("office_training.torch.cuda.device_count", return_value=2))
            for count, expected in ((1, [0, 0, 0, 0]), (2, [0, 0, 1, 1])):
                with self.subTest(gpu_count=count):
                    args = SimpleNamespace(enable_gpu=True, gpu_count=count)
                    self.assertEqual(client_devices(args),
                                     [torch.device("cuda", index) for index in expected])

    def test_cuda_rejects_unavailable_or_insufficient_devices(self):
        for available, visible, requested in ((False, 0, 1), (True, 1, 2)):
            with self.subTest(available=available, visible=visible, requested=requested):
                args = SimpleNamespace(enable_gpu=True, gpu_count=requested)
                with ExitStack() as mocks:
                    mocks.enter_context(patch("office_training.torch.cuda.is_available", return_value=available))
                    mocks.enter_context(patch("office_training.torch.cuda.device_count", return_value=visible))
                    with self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES"):
                        client_devices(args)

class DualWorkerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(epochs=2, tmin=0.90, tmax=0.98, local_seed=3456)
        self.loaders = [SimpleNamespace(), SimpleNamespace()]
        self.devices = [torch.device("cpu", index) for index in (0, 0, 1, 1)]
        self.files = [Path(f"client-{index}.tsv") for index in range(4)]
        self.client_indices = {path: index for index, path in enumerate(self.files)}
        self.models = [SimpleNamespace(student_bert_models=nn.Linear(1, 1, bias=False))
                       for _ in self.files]
        with torch.no_grad():
            for model in self.models:
                model.student_bert_models.weight.fill_(3.0)
        self.optimizers = [object() for _ in self.files]

    def run_epoch(self, fake_train_client):
        with ExitStack() as mocks:
            mocks.enter_context(patch("office_training.torch.cuda.device", side_effect=lambda device: nullcontext()))
            mocks.enter_context(patch("office_training.torch.cuda.synchronize"))
            mocks.enter_context(patch("office_training.train_client", side_effect=fake_train_client))
            return train_epoch(self.args, self.models, self.optimizers, self.loaders,
                               self.files, self.devices, micro_batch_size=2, epoch=1)

    def test_two_workers_train_then_aggregate_in_client_order(self):
        first_update = threading.Barrier(2, timeout=5)
        observed = {}

        def train_on_cpu(args, model, optimizer, loader, path, device, micro_batch_size, epoch, stop_event=None):
            client = self.client_indices[path]
            observed[client] = (threading.get_ident(), loader, device, optimizer)
            if client in (0, 2):
                first_update.wait()
            with torch.no_grad():
                model.student_bert_models.weight.add_(client + 1)
            return client + 1, float(4 - client)

        result = self.run_epoch(train_on_cpu)

        worker_ids = [observed[client][0] for client in range(4)]
        self.assertEqual(worker_ids[0], worker_ids[1])
        self.assertEqual(worker_ids[2], worker_ids[3])
        self.assertNotEqual(worker_ids[0], worker_ids[2])
        for client in range(4):
            _, loader, device, optimizer = observed[client]
            self.assertIs(loader, self.loaders[client // 2])
            self.assertEqual(device, self.devices[client])
            self.assertIs(optimizer, self.optimizers[client])
        self.assertEqual(result["client_steps"], [1, 2, 3, 4])
        self.assertEqual(result["client_losses"], [4.0, 3.0, 2.0, 1.0])
        self.assertEqual(result["uplink_payload_bytes"], 16)
        self.assertEqual(result["downlink_payload_bytes"], 16)
        for model in self.models:
            self.assertEqual(model.student_bert_models.weight.item(), 5.5)

    def test_second_worker_failure_cancels_first_before_aggregation(self):
        both_running = threading.Barrier(2, timeout=5)
        first_cancelled = threading.Event()
        observed = []

        def fail_on_second_worker(args, model, optimizer, loader, path, device, micro_batch_size, epoch, stop_event):
            client = self.client_indices[path]
            observed.append(client)
            both_running.wait()
            if client == 2:
                raise RuntimeError("simulated second device failure")
            if not stop_event.wait(timeout=5):
                raise AssertionError("First worker never received cancellation.")
            first_cancelled.set()
            return None

        with patch("office_training.encode_update") as encode:
            with self.assertRaisesRegex(RuntimeError, "simulated second device failure"):
                self.run_epoch(fail_on_second_worker)
        self.assertTrue(first_cancelled.is_set())
        self.assertCountEqual(observed, [0, 2])
        encode.assert_not_called()
