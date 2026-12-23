"""Full-data FedKD and adaptive uplink training, with epoch checkpoints."""

import json
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from threading import Event

import numpy as np
import torch

from adaptive_uplink import FeedbackConfig, update_feedback
from dataloader import DataLoaderTrain
from model_bert import ModelBert
from office_checkpoint import restore_epoch_checkpoint, save_epoch_checkpoint
from preprocess import get_doc_input_bert, read_news_bert


CLIENT_COUNT = 4
NON_TRAINING_OPTIONS = {
    'gpu_count', 'load_ckpt_name', 'log_steps', 'mode', 'model_dir', 'resume', 'stop_after_epoch', 'test_date',
    'local_cpu', 'public_bert', 'local_clients', 'local_train_limit', 'local_eval_limit',
    'local_student_layers', 'client_schedule', 'eval_model', 'eval_each_round', 'uplink_policy',
}


def encoder_classes(model_type):
    if model_type == 'bert':
        from transformers import BertConfig, BertModel, BertTokenizerFast

        return BertConfig, BertModel, BertTokenizerFast
    if model_type == 'tnlrv3':
        try:
            from tnlrv3.configuration_tnlrv3 import TuringNLRv3Config
            from tnlrv3.modeling import TuringNLRv3ForSequenceClassification
            from tnlrv3.tokenization_tnlrv3 import TuringNLRv3Tokenizer
        except ModuleNotFoundError as error:
            if error.name == 'tnlrv3':
                raise RuntimeError('The UniLM baseline requires the TNLRv3 module used by the server run.') from error
            raise
        return TuringNLRv3Config, TuringNLRv3ForSequenceClassification, TuringNLRv3Tokenizer
    raise ValueError(f'Unsupported encoder: {model_type}')


def train_client_batches(path, batch_size):
    positives, rows = [], []
    with path.open('rb') as stream:
        for line in stream:
            line = line.rstrip(b'\r\n')
            impressions = line.split(b'\t')[-1].split()
            if not any(item.endswith(b'-0') for item in impressions):
                continue
            for item in impressions:
                if item.endswith(b'-1'):
                    positives.append(item[:-2])
                    rows.append(line)
                    if len(positives) == batch_size:
                        yield positives, rows
                        positives, rows = [], []
    if positives:
        yield positives, rows


def student_parameters(model):
    return {name: parameter for name, parameter in model.student_bert_models.named_parameters()
            if parameter.requires_grad}


def encode_update(update, energy):
    if update.ndim == 2 and torch.count_nonzero(update):
        u, singular, vh = torch.linalg.svd(update, full_matrices=False)
        cumulative = (singular / singular[0]).square().cumsum(dim=0)
        rank = min(len(singular), int(torch.searchsorted(cumulative, energy * cumulative[-1], right=True)) + 1)
        if rank * (sum(update.shape) + 1) < update.numel():
            return u[:, :rank], singular[:rank], vh[:rank, :]
    return update


def decode_update(payload):
    if isinstance(payload, tuple):
        u, singular, vh = payload
        return (u * singular) @ vh
    return payload


def payload_bytes(payload):
    tensors = payload if isinstance(payload, tuple) else (payload,)
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def encode_adaptive_update(delta, previous, config):
    threshold = config.tau0 if previous is None else previous.threshold
    compensated = delta if previous is None else delta + previous.residual.to(delta)
    payload = encode_update(compensated, threshold)
    reconstructed = decode_update(payload)
    state, stats = update_feedback(delta, compensated - reconstructed, previous, config)
    stats.update(
        energy_threshold=threshold,
        encoding='factors' if isinstance(payload, tuple) else 'dense',
        transmitted_rank=payload[1].numel() if isinstance(payload, tuple) else None,
        uplink_bytes=payload_bytes(payload),
    )
    return reconstructed, replace(state, residual=state.residual.cpu()), stats


def client_devices(args):
    if not args.enable_gpu:
        if args.gpu_count != 1:
            raise ValueError('--gpu-count 2 requires --enable_gpu true.')
        return [torch.device('cpu')] * CLIENT_COUNT
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpu_count:
        raise RuntimeError(f'Expected {args.gpu_count} visible CUDA device(s). Check CUDA_VISIBLE_DEVICES.')
    clients_per_device = CLIENT_COUNT // args.gpu_count
    return [torch.device('cuda', index) for index in range(args.gpu_count)
            for _ in range(clients_per_device)]


def make_models(args, config_type, model_type, counts, devices):
    teacher_config = config_type.from_pretrained(args.config_name, output_hidden_states=True)
    student_config = config_type.from_pretrained(args.config_name, output_hidden_states=True)
    if args.student_layers >= teacher_config.num_hidden_layers:
        raise ValueError('The student needs fewer layers than the teacher.')
    student_config.num_hidden_layers = args.student_layers
    options = ({'local_files_only': True, 'use_safetensors': True, 'add_pooling_layer': False,
                'attn_implementation': 'eager'} if args.model_type == 'bert' else
               {'from_tf': '.ckpt' in args.model_name_or_path})
    models, optimizers = [], []
    for device in devices:
        student = model_type.from_pretrained(args.model_name_or_path, config=student_config, **options)
        teacher = model_type.from_pretrained(args.model_name_or_path, config=teacher_config, **options)
        for encoder in (teacher, student):
            for name, parameter in encoder.named_parameters():
                if 'embeddings' in name:
                    parameter.requires_grad_(False)
        model = ModelBert(args, teacher, student, *counts).to(device)
        if models:
            model.student_bert_models.load_state_dict(models[0].student_bert_models.state_dict())
        student_group = tuple(model.student_bert_models.parameters())
        student_ids = {id(parameter) for parameter in student_group}
        teacher_group = [parameter for parameter in model.parameters() if id(parameter) not in student_ids]
        optimizers.append(torch.optim.Adam([
            {'params': teacher_group, 'lr': args.teacher_lr},
            {'params': student_group, 'lr': args.student_lr},
        ]))
        models.append(model)
    return models, optimizers


def train_client(args, model, optimizer, loader, path, device, micro_batch_size, epoch, *, stop_event=None):
    model.train()
    running_loss = 0.0
    steps = 0
    for positives, rows in islice(train_client_batches(path, args.batch_size), args.max_steps_per_epoch):
        if stop_event is not None and stop_event.is_set():
            return None
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(rows), micro_batch_size):
            stop = offset + micro_batch_size
            part = rows[offset:stop]
            log_ids, mask, news_ids, targets, *other = (
                item.to(device) for item in loader._process((positives[offset:stop], part))
            )
            loss, _ = model(news_ids, log_ids, mask, targets, *other)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss on {path}.')
            scaled_loss = loss * (len(part) / len(rows))
            scaled_loss.backward()
            running_loss += scaled_loss.item()
        optimizer.step()
        steps += 1
        if steps % args.log_steps == 0:
            logging.info('Epoch %d, %s: %d batches, loss %.6f',
                         epoch, path.name, steps, running_loss / steps)
    if not steps:
        raise RuntimeError(f'No training batches in {path}.')
    optimizer.zero_grad(set_to_none=True)
    logging.info('Epoch %d, %s: %d batches', epoch, path.name, steps)
    return steps, running_loss / steps


def train_device_group(args, jobs, loader, device, micro_batch_size, epoch, first_client, stop_event):
    statistics = []
    try:
        with torch.cuda.device(device):
            for client, (model, optimizer, path) in enumerate(jobs, start=first_client):
                if stop_event.is_set():
                    break
                loader.negative_sampling_rng = random.Random(f'{args.local_seed}:{epoch}:{client}')
                stats = train_client(args, model, optimizer, loader, path, device, micro_batch_size, epoch,
                                     stop_event=stop_event)
                if stats is None:
                    break
                statistics.append(stats)
            torch.cuda.synchronize(device)
        return statistics
    except BaseException:
        stop_event.set()
        raise


def train_epoch(args, models, optimizers, loaders, files, devices, micro_batch_size, epoch,
                *, feedback_state=None, feedback_config=None):
    energy = args.tmin + (epoch - 1) / max(args.epochs - 1, 1) * (args.tmax - args.tmin)
    shared_parameters = [student_parameters(model) for model in models]
    snapshot = {name: parameter.detach().cpu().clone() for name, parameter in shared_parameters[0].items()}
    sums = {name: torch.zeros_like(value) for name, value in snapshot.items()}
    jobs = list(zip(models, optimizers, files))
    if len(loaders) == 2:
        stop_event = Event()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(train_device_group, args, jobs[:2], loaders[0], devices[0],
                                micro_batch_size, epoch, 0, stop_event)
            second = pool.submit(train_device_group, args, jobs[2:], loaders[1], devices[2],
                                 micro_batch_size, epoch, 2, stop_event)
            try:
                statistics = first.result() + second.result()
            except BaseException:
                stop_event.set()
                raise
    else:
        statistics = None
    steps, losses = [], []
    uplink_bytes, downlink_bytes = 0, 0
    next_feedback, uplink_layers = {}, []
    for client, ((model, optimizer, path), parameters, device) in enumerate(zip(jobs, shared_parameters, devices)):
        if statistics is None:
            count, loss = train_client(args, model, optimizer, loaders[0], path, device, micro_batch_size, epoch)
        else:
            count, loss = statistics[client]
        steps.append(count)
        losses.append(loss)
        with torch.no_grad():
            previous_layers = feedback_state.get(client, {}) if feedback_state is not None else {}
            next_layers = {}
            for name, parameter in parameters.items():
                delta = parameter.detach() - snapshot[name].to(device)
                if feedback_state is not None and delta.ndim == 2 and delta.is_floating_point():
                    reconstructed, state, stats = encode_adaptive_update(
                        delta, previous_layers.get(name), feedback_config)
                    next_layers[name] = state
                    uplink_layers.append(dict(client_id=client, parameter_name=name, **stats))
                    uplink_bytes += stats['uplink_bytes']
                else:
                    payload = encode_update(delta, energy)
                    reconstructed = decode_update(payload)
                    uplink_bytes += payload_bytes(payload)
                sums[name].add_(reconstructed.cpu())
            if feedback_state is not None:
                next_feedback[client] = next_layers
    with torch.no_grad():
        aggregation_device = devices[0]
        for name, total in sums.items():
            payload = encode_update(total.div_(len(models)).to(aggregation_device), energy)
            downlink_bytes += len(models) * payload_bytes(payload)
            parameter = snapshot[name].to(aggregation_device) + decode_update(payload)
            for parameters in shared_parameters:
                parameters[name].copy_(parameter)
    result = dict(epoch=epoch, client_steps=steps, client_losses=losses,
                  uplink_payload_bytes=uplink_bytes, downlink_payload_bytes=downlink_bytes)
    if feedback_state is None:
        result['threshold'] = energy
    else:
        feedback_state.update(next_feedback)
        result.update(downlink_threshold=energy, uplink_layers=uplink_layers)
    return result


def write_training_report(output, args, history):
    destination = output / 'training.json'
    temporary = destination.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump({'config': vars(args), 'training': history}, stream, indent=2)
        stream.write('\n')
    temporary.replace(destination)


def train(args):
    micro_batch_size = args.batch_size if args.micro_batch_size is None else args.micro_batch_size
    if (min(args.epochs, args.batch_size, args.log_steps,
            args.teacher_lr, args.student_lr) <= 0
            or (args.max_steps_per_epoch is not None and args.max_steps_per_epoch <= 0)
            or not 1 <= micro_batch_size <= args.batch_size or not 0 < args.tmin <= args.tmax <= 1):
        raise ValueError('Invalid training sizes, learning rates or energy thresholds.')
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        raise ValueError('--stop-after-epoch must be between 1 and --epochs.')
    if (args.market != 'MIND' or args.news_attributes != ['title'] or args.process_uet
            or args.process_bing or args.debias or not args.apply_turing):
        raise ValueError('Single-process training expects MIND, title-only input and --debias false.')
    if args.load_ckpt_name and args.mode == 'train':
        raise ValueError('Use --resume for training. --load_ckpt_name selects an evaluation checkpoint.')
    policy = getattr(args, 'uplink_policy', 'legacy')
    if policy not in ('legacy', 'adaptive'):
        raise ValueError('Full-data training supports the legacy and adaptive uplink policies.')
    feedback_state, feedback_config = None, None
    if policy == 'adaptive':
        feedback_state = {}
        feedback_config = FeedbackConfig(
            tau0=args.adaptive_tau0, tau_min=args.adaptive_tau_min, tau_max=args.adaptive_tau_max,
            target=args.adaptive_target, beta=args.adaptive_beta, eta=args.adaptive_eta,
            gamma=args.adaptive_gamma, eps=args.adaptive_eps,
        )
    logging.info('Uplink policy: %s, total epochs: %d, per-client batch cap: %s',
                 policy, args.epochs, args.max_steps_per_epoch)
    if feedback_config is not None:
        logging.info('Adaptive uplink feedback: %s', feedback_config)
    devices = client_devices(args)
    logging.info('Client devices: %s (CUDA_VISIBLE_DEVICES=%s)',
                 ', '.join(map(str, devices)), os.environ.get('CUDA_VISIBLE_DEVICES'))
    if devices[0].type == 'cpu':
        torch.set_num_threads(min(2, torch.get_num_threads()))

    output = Path(args.model_dir).resolve()
    checkpoints = list(output.glob('epoch-*.pt'))
    if (checkpoints or (output / 'training.json').exists()) and not args.resume:
        raise ValueError('This output directory already contains a run. Pass --resume or use another --model_dir.')
    resume_path = Path(args.resume).resolve() if args.resume else None
    if checkpoints and (resume_path is None or resume_path not in checkpoints):
        raise ValueError('Resume into the checkpoint directory or use a new output directory.')

    random.seed(args.local_seed)
    np.random.seed(args.local_seed)
    torch.manual_seed(args.local_seed)
    training_dir = Path(args.root_data_dir) / args.market / args.train_date
    files = sorted(training_dir.glob(args.filename_pat))
    if len(files) != CLIENT_COUNT:
        raise ValueError(f'Expected {CLIENT_COUNT} client shards in {training_dir}, found {len(files)}.')
    news_path = training_dir / 'news.tsv'
    config = {
        key: value for key, value in vars(args).items()
        if key not in NON_TRAINING_OPTIONS and not key.startswith('adaptive_')
    }
    if feedback_config is not None:
        config.update(uplink_policy=policy, feedback_config=asdict(feedback_config))
    if args.gpu_count == 2:
        config['client_devices'] = list(map(str, devices))
        config['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
        config['cuda_device_order'] = os.environ.get('CUDA_DEVICE_ORDER')
    for key in ('root_data_dir', 'model_name_or_path', 'config_name', 'tokenizer_name'):
        config[key] = str(Path(config[key]).resolve())
    config['input_files'] = {}
    for path in [news_path, *files]:
        info = path.stat()
        config['input_files'][path.name] = [info.st_size, info.st_mtime_ns]

    config_type, model_type, tokenizer_type = encoder_classes(args.model_type)
    tokenizer = tokenizer_type.from_pretrained(args.tokenizer_name, do_lower_case=args.do_lower_case,
                                               local_files_only=True)
    news, index, categories, domains, subcategories = read_news_bert(str(news_path), args, tokenizer)
    arrays = get_doc_input_bert(news, index, categories, domains, subcategories, args)
    features = np.concatenate([array for array in arrays if array is not None], axis=1)
    del news, arrays
    metadata = dict(category_dict=categories, domain_dict=domains,
                    subcategory_dict=subcategories, word_dict=None)
    loaders = [DataLoaderTrain(None, None, args, 1, 0, 0, index, features, None,
                               enable_prefetch=False, enable_shuffle=False, enable_gpu=False)
               for _ in range(args.gpu_count)]
    models, optimizers = make_models(args, config_type, model_type,
                                    (len(categories), len(domains), len(subcategories)), devices)
    completed, history = 0, []
    if resume_path:
        completed, history, _ = restore_epoch_checkpoint(
            resume_path, config=config, models=models, optimizers=optimizers, feedback_state=feedback_state)
        if any((output / f'epoch-{epoch}.pt').exists() for epoch in range(completed + 1, args.epochs + 1)):
            raise ValueError('This output directory contains epochs newer than --resume.')
        write_training_report(output, args, history)
        logging.info('Restored epoch %d from %s', completed, resume_path)

    last_epoch = args.stop_after_epoch or args.epochs
    if last_epoch < completed:
        raise ValueError('--stop-after-epoch precedes the checkpoint epoch.')
    for epoch in range(completed + 1, last_epoch + 1):
        result = train_epoch(args, models, optimizers, loaders, files, devices, micro_batch_size, epoch,
                             feedback_state=feedback_state, feedback_config=feedback_config)
        history.append(result)
        for direction in ('uplink', 'downlink'):
            key = f'{direction}_payload_bytes'
            result[f'cumulative_{key}'] = sum(record[key] for record in history)
        path = output / f'epoch-{epoch}.pt'
        save_epoch_checkpoint(path, completed_epoch=epoch, config=config, models=models,
                              optimizers=optimizers, training=history, metadata=metadata, feedback_state=feedback_state)
        write_training_report(output, args, history)
        summary = {key: value for key, value in result.items() if key != 'uplink_layers'}
        logging.info('Aggregation complete and checkpoint saved to %s: %s', path, summary)
