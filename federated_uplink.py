"""Shared digital aggregation for the controlled FedKD comparisons."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from adaptive_uplink import FeedbackConfig, decode_update, encode_update, feedback_step


WIRE_FORMAT = 'student-uplink-mode-rank-le32-v1'


def scheduled_threshold(args, round_number):
    if args.uplink_policy == 'fixed':
        return args.tmin
    return args.tmin + (args.tmax - args.tmin) * (round_number - 1) / max(args.epochs - 1, 1)


def participation_schedule(args, client_count):
    if not args.client_schedule:
        return [list(range(client_count)) for _ in range(args.epochs)]
    rounds = json.loads(Path(args.client_schedule).read_text(encoding='utf-8-sig'))
    if not isinstance(rounds, list) or len(rounds) != args.epochs:
        raise ValueError('The client schedule must contain one list per epoch.')
    for clients in rounds:
        if (not isinstance(clients, list) or not clients
                or any(type(client) is not int or not 0 <= client < client_count for client in clients)
                or len(set(clients)) != len(clients)):
            raise ValueError('Each round needs unique client IDs in the range 0 to client_count - 1.')
    return rounds


class StudentUplink:
    def __init__(self, args):
        self.policy = args.uplink_policy
        self.args = args
        self.config = FeedbackConfig(
            tau0=args.adaptive_tau0, tau_min=args.adaptive_tau_min, tau_max=args.adaptive_tau_max,
            target=args.adaptive_target, beta=args.adaptive_beta, eta=args.adaptive_eta,
            gamma=args.adaptive_gamma, eps=args.adaptive_eps,
        )
        self.feedback = {}
        self.participations = {}
        self.total_bytes = 0
        self.schedule = None
        self.next_rounds = {}

    def set_participation_schedule(self, schedule):
        self.schedule = [list(clients) for clients in schedule]
        self.next_rounds.clear()
        last_rounds = {}
        for number, clients in enumerate(self.schedule, start=1):
            for client in clients:
                if client in last_rounds:
                    self.next_rounds[last_rounds[client], client] = number
                last_rounds[client] = number

    def begin(self, round_number, snapshot, clients, threshold):
        return StudentRound(self, round_number, snapshot, clients, threshold)

    def checkpoint(self):
        checkpoint = {
            'wire_format': WIRE_FORMAT,
            'policy': self.policy,
            'feedback_config': asdict(self.config),
            'feedback': {client: {name: vars(layer).copy() for name, layer in layers.items()}
                         for client, layers in self.feedback.items()},
            'participations': dict(self.participations),
            'participation_schedule': self.schedule,
            'cumulative_uplink_bytes': self.total_bytes,
        }
        if self.policy in ('linear', 'fixed'):
            checkpoint['threshold_schedule'] = {
                'tmin': self.args.tmin,
                'tmax': self.args.tmin if self.policy == 'fixed' else self.args.tmax,
                'epochs': self.args.epochs,
            }
        return checkpoint


class StudentRound:
    def __init__(self, uplink, number, snapshot, clients, threshold):
        self.uplink = uplink
        self.number = number
        self.snapshot = snapshot
        self.clients = tuple(clients)
        self.threshold = threshold
        self.sums = {name: torch.zeros_like(parameter) for name, parameter in snapshot.items()}
        self.pending = {}
        self.layers = []
        self.finished = False

    @torch.no_grad()
    def submit(self, client, parameters):
        if client not in self.clients or client in self.pending:
            raise ValueError(f'Unexpected or duplicate update from client {client}.')
        if parameters.keys() != self.snapshot.keys():
            raise ValueError(f'Client {client} has a different set of shared student parameters.')
        self.pending[client] = None
        round_layers = {}
        previous_layers = self.uplink.feedback.get(client, {})
        participation = self.uplink.participations.get(client, 0) + 1
        next_round = self.uplink.next_rounds.get((self.number, client))
        for name, parameter in parameters.items():
            start = self.snapshot[name]
            delta = parameter.detach() - start.to(parameter.device)
            compressible = delta.is_floating_point() and delta.ndim >= 2
            if self.uplink.policy == 'dense' or not compressible:
                payload, _ = encode_update(delta, None, compressible=False)
                stats = {'candidate_rank': None, 'encoding': 'dense', 'uplink_bytes': len(payload)}
            else:
                previous = previous_layers.get(name)
                if previous is not None:
                    previous = replace(previous, residual=previous.residual.to(delta.device))
                threshold = None if self.uplink.policy == 'adaptive' else self.threshold
                payload, state, stats = feedback_step(delta, previous, self.uplink.config, threshold=threshold)
                if threshold is not None:
                    next_threshold = (scheduled_threshold(self.uplink.args, next_round)
                                      if next_round is not None else None)
                    state = replace(state, threshold=next_threshold)
                    stats['next_threshold'] = next_threshold
                round_layers[name] = replace(state, residual=state.residual.cpu())
            self.sums[name].add_(decode_update(payload, delta).to(start.device))
            self.layers.append(dict(round=self.number, client_id=client, participation=participation,
                                    next_participation_round=next_round, parameter_name=name, **stats))
        self.pending[client] = round_layers

    @torch.no_grad()
    def finish(self):
        if self.finished:
            raise RuntimeError('This round has already been aggregated.')
        if set(self.pending) != set(self.clients) or any(state is None for state in self.pending.values()):
            raise RuntimeError('Cannot aggregate before every participating client has submitted.')
        if not self.clients:
            raise RuntimeError('Cannot aggregate an empty set of clients.')
        updated = {name: self.snapshot[name] + total / len(self.clients)
                   for name, total in self.sums.items()}
        round_bytes = sum(layer['uplink_bytes'] for layer in self.layers)
        self.uplink.feedback.update(self.pending)
        for client in self.clients:
            self.uplink.participations[client] = self.uplink.participations.get(client, 0) + 1
        self.uplink.total_bytes += round_bytes
        self.finished = True
        return updated, dict(
            clients=list(self.clients),
            uplink_payload_bytes=round_bytes,
            cumulative_uplink_bytes=self.uplink.total_bytes,
            uplink_factor_layers=sum(layer['encoding'] == 'factors' for layer in self.layers),
            downlink_tensor_bytes=len(self.clients) * sum(t.numel() * t.element_size()
                                                         for t in self.snapshot.values()),
            wire_format=WIRE_FORMAT,
        )
