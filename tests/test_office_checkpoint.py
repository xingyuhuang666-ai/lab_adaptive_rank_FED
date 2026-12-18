import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from office_checkpoint import restore_epoch_checkpoint, save_epoch_checkpoint


def make_clients():
    models = [nn.Sequential(nn.Linear(3, 6), nn.Dropout(p=0.4), nn.Linear(6, 1))
              for _ in range(4)]
    optimizers = [torch.optim.Adam(model.parameters(), lr=0.01) for model in models]
    return models, optimizers


def train_epoch(models, optimizers, epoch):
    losses = []
    for model, optimizer in zip(models, optimizers):
        features = torch.randn(7, 3)
        target = torch.randn(7, 1) * random.random() + np.random.uniform()
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(features), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return {"epoch": epoch, "client_losses": losses}


class OfficeCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "epoch-1.pt"
        self.config = {"epochs": 2, "local_seed": 3456}
        self.metadata = {"category_dict": {"sports": 1}, "domain_dict": {},
                         "subcategory_dict": {}, "word_dict": None}
        random.seed(3456)
        np.random.seed(3456)
        torch.manual_seed(3456)
        self.models, self.optimizers = make_clients()

    def save_first_epoch(self):
        history = [train_epoch(self.models, self.optimizers, 1)]
        save_epoch_checkpoint(self.path, completed_epoch=1, config=self.config, models=self.models,
                              optimizers=self.optimizers, training=history, metadata=self.metadata)
        return history

    def test_exact_cpu_continuation(self):
        history = self.save_first_epoch()
        continuous_second = train_epoch(self.models, self.optimizers, 2)
        expected_rng = (random.random(), np.random.uniform(), torch.rand(3))

        random.seed(9)
        np.random.seed(9)
        torch.manual_seed(9)
        resumed_models, resumed_optimizers = make_clients()
        epoch, restored_history, metadata = restore_epoch_checkpoint(
            self.path, config=self.config, models=resumed_models, optimizers=resumed_optimizers
        )
        self.assertEqual((epoch, restored_history, metadata), (1, history, self.metadata))
        self.assertEqual(train_epoch(resumed_models, resumed_optimizers, 2), continuous_second)
        self.assertEqual(random.random(), expected_rng[0])
        self.assertEqual(np.random.uniform(), expected_rng[1])
        torch.testing.assert_close(torch.rand(3), expected_rng[2], rtol=0, atol=0)

        for actual, expected in zip(resumed_models, self.models):
            torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)
        for actual, expected in zip(resumed_optimizers, self.optimizers):
            torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)

        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["category_dict"], self.metadata["category_dict"])
        torch.testing.assert_close(checkpoint["model_state_dict"], checkpoint["client_model_state_dicts"][0])

    def test_incompatible_config_does_not_mutate_models(self):
        self.save_first_epoch()
        models, optimizers = make_clients()
        expected = [{name: value.clone() for name, value in model.state_dict().items()} for model in models]
        torch_rng = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "config differs.*epochs"):
            restore_epoch_checkpoint(self.path, config={**self.config, "epochs": 3},
                                     models=models, optimizers=optimizers)
        for model, state in zip(models, expected):
            torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        self.assertTrue(all(not optimizer.state for optimizer in optimizers))
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))

    def test_weights_only_checkpoint_rejected_with_recovery_options(self):
        torch.save({"model_state_dict": self.models[0].state_dict()}, self.path)
        with self.assertRaisesRegex(ValueError, "weights-only.*evaluation.*start a new run"):
            restore_epoch_checkpoint(self.path, config=self.config, models=self.models,
                                     optimizers=self.optimizers)

    def test_partial_save_keeps_previous_checkpoint(self):
        history = self.save_first_epoch()
        original = self.path.read_bytes()

        def fail_mid_write(checkpoint, stream):
            stream.write(b"partial")
            raise OSError("disk full")

        with patch("office_checkpoint.torch.save", side_effect=fail_mid_write):
            with self.assertRaisesRegex(OSError, "disk full"):
                save_epoch_checkpoint(self.path, completed_epoch=1, config=self.config, models=self.models,
                                      optimizers=self.optimizers, training=history, metadata=self.metadata)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
