"""Write and restore complete FedKD checkpoints at epoch boundaries."""

import errno
import os
import pickle
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from adaptive_uplink import LayerFeedback


CHECKPOINT_FORMAT = "fedkd-office-epoch-v1"
CLIENT_COUNT = 4
FIELDS = {
    "checkpoint_format", "completed_epoch", "config", "model_state_dict",
    "client_model_state_dicts", "optimizer_state_dicts", "training", "rng", "metadata",
}
RESERVED_FIELDS = FIELDS | {"feedback_state"}


def _validate_clients(models, optimizers):
    if len(models) != CLIENT_COUNT or len(optimizers) != CLIENT_COUNT:
        raise ValueError("A complete FedKD checkpoint requires four models and four optimizers.")


def _validate_history(completed_epoch, training):
    if (type(completed_epoch) is not int or completed_epoch < 1
            or not isinstance(training, list) or len(training) != completed_epoch
            or any(not isinstance(row, dict) or row.get("epoch") != epoch
                   for epoch, row in enumerate(training, start=1))):
        raise ValueError("Training history must contain each completed epoch in order.")


def _cuda_devices(models):
    return sorted({parameter.device.index
                   for model in models for parameter in model.parameters()
                   if parameter.is_cuda})


def _rng_state(models):
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": {device: torch.cuda.get_rng_state(device) for device in _cuda_devices(models)},
    }


def _validate_rng(state, models):
    try:
        if sorted(state["cuda"]) != _cuda_devices(models):
            raise ValueError("CUDA RNG states do not match the client model devices.")
        algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
        numpy_state = (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian)
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(numpy_state)
        torch.Generator(device="cpu").set_state(state["torch"])
        for device, value in state["cuda"].items():
            torch.Generator(device=torch.device("cuda", device)).set_state(value)
    except (AttributeError, KeyError, TypeError, RuntimeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid random-number generator state in checkpoint. {exc}") from exc
    return numpy_state


def _sync_directory(path):
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(descriptor)


def _validate_feedback(feedback, models, epoch):
    if not isinstance(feedback, dict) or feedback.keys() != set(range(CLIENT_COUNT)):
        raise ValueError("Checkpoint feedback must cover all four clients.")
    for client, model in enumerate(models):
        expected = {name: parameter for name, parameter in model.student_bert_models.named_parameters()
                    if parameter.requires_grad and parameter.is_floating_point() and parameter.ndim == 2}
        layers = feedback[client]
        if not isinstance(layers, dict) or layers.keys() != expected.keys():
            raise ValueError(f"Checkpoint feedback layer names differ for client {client}.")
        for name, layer in layers.items():
            parameter = expected[name]
            if (not isinstance(layer, LayerFeedback)
                    or not torch.is_tensor(layer.residual)
                    or layer.residual.shape != parameter.shape or layer.residual.dtype != parameter.dtype
                    or type(layer.participations) is not int or layer.participations != epoch
                    or type(layer.threshold) not in (float, int) or not 0 < layer.threshold <= 1
                    or type(layer.smoothed) not in (float, int) or not 0 <= layer.smoothed <= 1):
                raise ValueError(f"Invalid checkpoint feedback for client {client}: {name}.")


def _serialize_feedback(feedback, models, epoch):
    _validate_feedback(feedback, models, epoch)
    return {
        client: {name: {**vars(layer), "residual": layer.residual.detach().cpu()}
                 for name, layer in layers.items()}
        for client, layers in feedback.items()
    }


def _deserialize_feedback(saved, models, epoch):
    try:
        feedback = {client: {name: LayerFeedback(**layer) for name, layer in layers.items()}
                    for client, layers in saved.items()}
    except (AttributeError, TypeError) as exc:
        raise ValueError("Invalid per-layer feedback in checkpoint.") from exc
    _validate_feedback(feedback, models, epoch)
    return feedback


def save_epoch_checkpoint(path, *, completed_epoch, config, models, optimizers, training, metadata,
                          feedback_state=None):
    """Publish a durable checkpoint only after serializing the complete epoch."""
    _validate_clients(models, optimizers)
    _validate_history(completed_epoch, training)
    if not isinstance(config, dict) or not isinstance(metadata, dict):
        raise ValueError("Checkpoint config and metadata must be dictionaries.")
    if RESERVED_FIELDS.intersection(metadata):
        raise ValueError("Checkpoint metadata contains a reserved field name.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_states = [model.state_dict() for model in models]
    checkpoint = {
        **metadata,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "completed_epoch": completed_epoch,
        "config": config,
        "model_state_dict": model_states[0],
        "client_model_state_dicts": model_states,
        "optimizer_state_dicts": [optimizer.state_dict() for optimizer in optimizers],
        "training": training,
        "rng": _rng_state(models),
        "metadata": metadata,
    }
    if feedback_state is not None:
        checkpoint["feedback_state"] = _serialize_feedback(feedback_state, models, completed_epoch)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_model_state(saved, model, client):
    expected = model.state_dict()
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise ValueError(f"Checkpoint parameter names differ for client {client}.")
    for name, value in saved.items():
        parameter = expected[name]
        if (not torch.is_tensor(value) or value.shape != parameter.shape
                or value.dtype != parameter.dtype):
            raise ValueError(f"Checkpoint parameter shape or dtype differs for client {client}: {name}.")


def _validate_optimizer_state(saved, optimizer, client):
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ValueError(f"Checkpoint optimizer state is missing for client {client}.")
    groups = saved.get("param_groups")
    expected = optimizer.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(expected):
        raise ValueError(f"Checkpoint optimizer groups differ for client {client}.")
    if any(not isinstance(group, dict) or group.keys() != current.keys()
           or group["params"] != current["params"] for group, current in zip(groups, expected)):
        raise ValueError(f"Checkpoint optimizer parameters differ for client {client}.")
    parameter_ids = {parameter for group in expected for parameter in group["params"]}
    if any(parameter not in parameter_ids or not isinstance(state, dict)
           for parameter, state in saved["state"].items()):
        raise ValueError(f"Invalid checkpoint optimizer parameter state for client {client}.")


def restore_epoch_checkpoint(path, *, config, models, optimizers, feedback_state=None):
    """Restore a complete epoch into initialized clients and return its history."""
    _validate_clients(models, optimizers)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError("Cannot read a complete epoch checkpoint safely. Use a checkpoint from this "
                         "training entry point or start a new run.") from exc
    if not isinstance(checkpoint, dict) or "checkpoint_format" not in checkpoint:
        raise ValueError("This is a weights-only or older checkpoint. Use it for evaluation, "
                         "start a new run, or resume from a complete epoch checkpoint.")
    if checkpoint["checkpoint_format"] != CHECKPOINT_FORMAT or FIELDS.difference(checkpoint):
        raise ValueError("Incomplete or unsupported FedKD epoch checkpoint format.")
    saved_config = checkpoint["config"]
    if not isinstance(saved_config, dict) or not isinstance(config, dict):
        raise ValueError("Checkpoint config and current config must be dictionaries.")
    if saved_config != config:
        changed = set(saved_config) ^ set(config)
        changed.update(key for key in saved_config.keys() & config.keys()
                       if saved_config[key] != config[key])
        raise ValueError(f"Checkpoint config differs in: {', '.join(sorted(changed))}.")

    epoch, history = checkpoint["completed_epoch"], checkpoint["training"]
    _validate_history(epoch, history)
    metadata = checkpoint["metadata"]
    if not isinstance(metadata, dict) or RESERVED_FIELDS.intersection(metadata):
        raise ValueError("Invalid checkpoint metadata.")
    model_states, optimizer_states = checkpoint["client_model_state_dicts"], checkpoint["optimizer_state_dicts"]
    if not isinstance(model_states, list) or not isinstance(optimizer_states, list):
        raise ValueError("Invalid checkpoint client states.")
    _validate_clients(model_states, optimizer_states)
    for client, (model, state) in enumerate(zip(models, model_states)):
        _validate_model_state(state, model, client)
    for client, (optimizer, state) in enumerate(zip(optimizers, optimizer_states)):
        _validate_optimizer_state(state, optimizer, client)
    rng = checkpoint["rng"]
    numpy_state = _validate_rng(rng, models)
    has_feedback = "feedback_state" in checkpoint
    if has_feedback != (feedback_state is not None):
        raise ValueError("Checkpoint feedback does not match the selected training policy.")
    if has_feedback:
        if not isinstance(feedback_state, dict):
            raise ValueError("Feedback restore requires a mutable dictionary.")
        restored_feedback = _deserialize_feedback(checkpoint["feedback_state"], models, epoch)

    for model, state in zip(models, model_states):
        model.load_state_dict(state, strict=True)
    for optimizer, state in zip(optimizers, optimizer_states):
        optimizer.load_state_dict(state)
    random.setstate(rng["python"])
    np.random.set_state(numpy_state)
    torch.set_rng_state(rng["torch"])
    for device, value in rng["cuda"].items():
        torch.cuda.set_rng_state(value, device)
    if has_feedback:
        feedback_state.clear()
        feedback_state.update(restored_feedback)
    return epoch, history, metadata
