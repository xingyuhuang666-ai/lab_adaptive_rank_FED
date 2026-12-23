import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from office_training import train
from parameters import parse_args


class ToyRecommendationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.student_bert_models = nn.Linear(8, 8, bias=False)
        nn.init.zeros_(self.student_bert_models.weight)
        self.register_buffer('gradient', torch.diag(torch.tensor([4., 0.7, 0.4, 0., 0., 0., 0., 0.])))

    def forward(self, news_ids, log_ids, mask, targets):
        scale = (0.5 + random.random() + np.random.uniform()) * (0.5 + torch.rand(()))
        loss = (self.student_bert_models.weight * self.gradient).sum() * scale
        return loss, None


class ToyLoader:
    def __init__(self, *args, **kwargs):
        pass

    def _process(self, batch):
        return (torch.tensor(0),) * 4


def make_toy_clients(args, config_type, model_type, counts, devices):
    models = [ToyRecommendationModel().to(device) for device in devices]
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.2) for model in models]
    return models, optimizers


class OfficeAdaptiveResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.root = Path(directory.name)
        train_dir = self.root / 'MIND' / 'train'
        train_dir.mkdir(parents=True)
        (train_dir / 'news.tsv').touch()
        for client in range(4):
            (train_dir / f'behaviors_client_{client}.tsv').write_bytes(
                b'1\tuser\ttime\t\tA-1 B-0 C-1\n2\tuser\ttime\t\tB-0 D-1\n'
            )

        models_and_preprocessing = patch.multiple(
            'office_training', encoder_classes=Mock(return_value=(None, None, Mock())),
            read_news_bert=Mock(return_value=({}, {}, {}, {}, {})),
            get_doc_input_bert=Mock(return_value=(np.zeros((1, 1)),)),
            make_models=make_toy_clients, DataLoaderTrain=ToyLoader,
        )
        models_and_preprocessing.start()
        self.addCleanup(models_and_preprocessing.stop)

    def run_training(self, directory, *options, policy='adaptive'):
        argv = [
            'run.py', '--mode', 'train', '--market', 'MIND', '--enable_gpu', 'false',
            '--enable_hvd', 'false', '--debias', 'false', '--root_data_dir', str(self.root),
            '--train_date', 'train', '--filename_pat', 'behaviors_client_*.tsv',
            '--batch_size', '2', '--micro-batch-size', '1', '--local-seed', '3456',
            '--model_dir', str(directory), '--uplink-policy', policy, *options,
        ]
        with patch.object(sys, 'argv', argv):
            train(parse_args())

    def test_resume_matches_continuous_training_and_uses_saved_feedback(self):
        continuous = self.root / 'continuous'
        resumed = self.root / 'resumed'
        self.run_training(continuous)
        self.run_training(resumed, '--stop-after-epoch', '1')
        first_checkpoint = resumed / 'epoch-1.pt'
        self.assertTrue(first_checkpoint.is_file())
        self.assertFalse((resumed / 'epoch-2.pt').exists())
        self.run_training(resumed, '--resume', str(first_checkpoint))

        expected = torch.load(continuous / 'epoch-3.pt', map_location='cpu', weights_only=True)
        actual = torch.load(resumed / 'epoch-3.pt', map_location='cpu', weights_only=True)
        self.assertEqual(actual['training'], expected['training'])
        self.assertEqual(actual['completed_epoch'], 3)
        for key in ('client_model_state_dicts', 'optimizer_state_dicts'):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

        first, second, third = actual['training']
        for record in (first, second, third):
            self.assertEqual(record['client_steps'], [2, 2, 2, 2])
        for previous, following in ((first, second), (second, third)):
            self.assertEqual(len(previous['uplink_layers']), 4)
            self.assertEqual([layer['next_threshold'] for layer in previous['uplink_layers']],
                             [layer['energy_threshold'] for layer in following['uplink_layers']])
        self.assertTrue(all(layer['energy_threshold'] == 0.95 and layer['relative_residual'] > 0
                            for layer in first['uplink_layers']))
        self.assertTrue(any(layer['residual_trend'] != 0 for layer in second['uplink_layers']))

    def test_adaptive_run_rejects_baseline_resume(self):
        baseline = self.root / 'baseline'
        self.run_training(baseline, '--epochs', '3', '--stop-after-epoch', '1', policy='legacy')
        with self.assertRaisesRegex(ValueError, 'config differs|feedback'):
            self.run_training(baseline, '--resume', str(baseline / 'epoch-1.pt'))
        self.assertFalse((baseline / 'epoch-2.pt').exists())
