"""Run the published MIND model and losses in a single Windows CPU process."""

import copy
import hashlib
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from transformers import BertModel, BertTokenizerFast

from dataloader import DataLoaderTest, DataLoaderTrain
from metrics import mrr_score, ndcg_score, roc_auc_score
from model_bert import ModelBert
from preprocess import get_doc_input_bert, read_news_bert


def read_mind(folder, args, tokenizer, limit):
    files = sorted(folder.glob(args.filename_pat))
    if not files and args.filename_pat == 'behaviors_*.tsv':
        files = sorted(folder.glob('behaviors.tsv'))
    if not files:
        raise SystemExit(f'Missing MIND impressions in {folder}. Expected behaviors.tsv or {args.filename_pat}.')
    news_file = folder / 'news.tsv'
    if not news_file.is_file():
        raise SystemExit(f'Missing MIND file: {news_file}')

    rows, required_news = [], set()
    for path in files:
        with path.open(encoding='utf-8') as stream:
            for raw in stream:
                _, user, _, history, impressions = raw.rstrip('\r\n').split('\t')
                labeled = [token.rsplit('-', 1) for token in impressions.split()]
                labels = {fields[-1] for fields in labeled if len(fields) == 2}
                if labels != {'0', '1'} or any(len(fields) != 2 for fields in labeled):
                    continue
                required_news.update(history.split()[-args.user_log_length:])
                required_news.update(news_id for news_id, _ in labeled)
                rows.append((user, labeled, raw.rstrip('\r\n').encode('utf-8')))
                if len(rows) == limit:
                    break
        if len(rows) == limit:
            break
    if not rows:
        raise SystemExit(f'No labeled MIND impressions in {folder}. For MIND-small evaluation use dev.')

    news, news_index, categories, domains, subcategories = read_news_bert(
        str(news_file), args, tokenizer, selected_ids=required_news,
    )
    arrays = get_doc_input_bert(news, news_index, categories, domains, subcategories, args)
    usable = [(user, labels, raw) for user, labels, raw in rows
              if all(news_id in news_index for news_id, _ in labels)]
    if not usable:
        raise SystemExit(f'No impressions with matching candidate news in {folder}.')
    logging.info('%s: %d news, %d labeled impressions, %d with all candidates present',
                 folder.name, len(news_index), len(rows), len(usable))
    return usable, news_index, np.concatenate([a for a in arrays if a is not None], axis=1)


def split_clients(rows, count):
    groups = [[] for _ in range(count)]
    for user, labels, raw in rows:
        digest = hashlib.blake2b(user.encode('utf-8'), digest_size=4).digest()
        groups[int.from_bytes(digest, 'little') % count].append((labels, raw))
    return groups


def make_models(args):
    path = Path(args.public_bert)
    for name in ('config.json', 'vocab.txt', 'model.safetensors'):
        if not (path / name).is_file():
            raise SystemExit(f'Missing public BERT file: {path / name}')
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    teacher = BertModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                       add_pooling_layer=False, attn_implementation='eager')
    if not 0 < args.local_student_layers < teacher.config.num_hidden_layers:
        raise SystemExit('The student needs fewer layers than the public BERT teacher.')
    student = copy.deepcopy(teacher)
    student.encoder.layer = student.encoder.layer[:args.local_student_layers]
    student.config.num_hidden_layers = args.local_student_layers
    teacher.embeddings.requires_grad_(False)
    student.embeddings.requires_grad_(False)
    template = ModelBert(args, teacher, student)
    return tokenizer, [copy.deepcopy(template) for _ in range(args.local_clients)]


@torch.no_grad()
def encode_gradient(gradient, energy):
    if gradient.ndim == 2 and torch.count_nonzero(gradient):
        u, singular, vh = torch.linalg.svd(gradient, full_matrices=False)
        cumulative = (singular / singular[0]).square().cumsum(dim=0)
        rank = min(len(singular), int(torch.searchsorted(cumulative, energy * cumulative[-1], right=True)) + 1)
        # Match the author's U, singular values and Vh representation.
        if rank * (sum(gradient.shape) + 1) < gradient.numel():
            return u[:, :rank], singular[:rank], vh[:rank, :]
    return gradient


def decode_gradient(payload):
    if isinstance(payload, tuple):
        u, singular, vh = payload
        return (u * singular) @ vh
    return payload


def payload_bytes(payload):
    tensors = payload if isinstance(payload, tuple) else (payload,)
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def student_parameters(model):
    return {name: parameter for name, parameter in model.student_bert_models.named_parameters()
            if parameter.requires_grad}


@torch.no_grad()
def copy_student_parameters(parameters, shared_student):
    for name, parameter in parameters.items():
        parameter.copy_(shared_student[name])


def train_local(args, models, data, *, uplink=None, layer_log=None, validation=None):
    rows, news_index, features = data
    clients = split_clients(rows, len(models))
    if any(not rows for rows in clients):
        raise SystemExit('At least one local client has no train impressions. Increase --local-train-limit or reduce --local-clients.')
    optimizer = [torch.optim.Adam(model.parameters(), lr=args.lr) for model in models]
    loader = DataLoaderTrain(None, None, args, 1, 0, 0, news_index, features, None,
                             enable_prefetch=False, enable_gpu=False)
    rng = random.Random(args.local_seed)
    history = []
    if uplink is not None:
        from federated_uplink import participation_schedule, scheduled_threshold

        schedule = participation_schedule(args, len(models))
        uplink.set_participation_schedule(schedule)
        shared_student = {name: parameter.detach().clone()
                          for name, parameter in student_parameters(models[0]).items()}
    else:
        schedule = [list(range(len(models))) for _ in range(args.epochs)]
    for round_index in range(args.epochs):
        round_number = round_index + 1
        participants = schedule[round_index]
        energy = (scheduled_threshold(args, round_number) if uplink is not None
                  else args.tmin + (args.tmax - args.tmin) * round_index / max(args.epochs - 1, 1))
        if uplink is not None:
            transfer = uplink.begin(round_number, shared_student, participants, energy)
        snapshots, uploads, losses = [], [], []
        for client in participants:
            model, opt, local_rows = models[client], optimizer[client], clients[client]
            model.train()
            parameters = student_parameters(model)
            if uplink is None:
                snapshot = {name: param.detach().clone() for name, param in parameters.items()}
                snapshots.append(snapshot)
            else:
                copy_student_parameters(parameters, shared_student)
            samples = [(news_id.encode('utf-8'), raw) for labels, raw in local_rows
                       for news_id, label in labels if label == '1']
            rng.shuffle(samples)
            for start in range(0, min(len(samples), args.max_steps_per_epoch * args.batch_size), args.batch_size):
                positives, lines = zip(*samples[start:start + args.batch_size])
                log_ids, mask, news, targets, *other = loader._process((positives, lines))
                opt.zero_grad(set_to_none=True)
                loss, _ = model(news, log_ids, mask, targets, *other)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss in local communication round {round_index + 1}')
                loss.backward()
                opt.step()
                losses.append(loss.item())
            if uplink is None:
                uploads.append({name: encode_gradient(param.detach() - snapshot[name], energy)
                                for name, param in parameters.items()})
            else:
                transfer.submit(client, parameters)

        report = dict(round=round_number, loss=float(np.mean(losses)), updates=len(losses))
        if uplink is None:
            report.update(threshold=energy, **aggregate_legacy(models, snapshots, uploads, energy))
        else:
            shared_student, communication = transfer.finish()
            report.update(communication)
            if args.uplink_policy in ('linear', 'fixed'):
                report['threshold'] = energy
            with layer_log.open('a', encoding='utf-8') as stream:
                for layer in transfer.layers:
                    stream.write(json.dumps(layer) + '\n')
        if validation is not None:
            if uplink is not None:
                # Evaluation reads the current global student from model 0.
                copy_student_parameters(student_parameters(models[0]), shared_student)
            report['evaluation'] = evaluate_local(args, models, validation)
        logging.info('Local round: %s', report)
        history.append(report)
    if uplink is not None:
        # Materialize the final shared student in each local checkpoint view.
        for model in models:
            copy_student_parameters(student_parameters(model), shared_student)
    return history


@torch.no_grad()
def aggregate_legacy(models, snapshots, uploads, energy):
    decoded = {name: torch.stack([decode_gradient(up[name]) for up in uploads]).mean(dim=0)
               for name in uploads[0]}
    download = {name: encode_gradient(update, energy) for name, update in decoded.items()}
    broadcast = {name: decode_gradient(payload) for name, payload in download.items()}
    for model, snapshot in zip(models, snapshots):
        for name, param in student_parameters(model).items():
            param.copy_(snapshot[name] + broadcast[name])
    return dict(uplink_payload_bytes=sum(payload_bytes(p) for up in uploads for p in up.values()),
                downlink_payload_bytes=len(models) * sum(payload_bytes(p) for p in download.values()),
                uplink_factor_layers=sum(isinstance(p, tuple) for up in uploads for p in up.values()),
                downlink_factor_layers=sum(isinstance(p, tuple) for p in download.values()))


@torch.no_grad()
def evaluate_local(args, models, data):
    rows, news_index, features = data
    measures = []
    role = args.eval_model or ('teacher' if args.uplink_policy == 'legacy' else 'student')
    shared_student_features = None
    if role == 'student':
        models[0].eval()
        shared_student_features = encode_eval_news(args, models[0].student_bert_models, features)
    for model, client in zip(models, split_clients(rows, len(models))):
        if not client:
            continue
        model.eval()
        encoded = (encode_eval_news(args, model.teacher_bert_models, features)
                   if shared_student_features is None else shared_student_features)
        loader = DataLoaderTest(None, None, args, 1, 0, 0, news_index, encoded, None,
                                enable_prefetch=False, enable_gpu=False)
        for start in range(0, len(client), args.batch_size):
            texts = [raw for _, raw in client[start:start + args.batch_size]]
            user_news, mask, candidates, _, labels, *other = loader._process(texts)
            for user, items, label in zip(model.user_encoder(user_news, mask, *other).numpy(), candidates, labels):
                scores = items @ user
                measures.append((roc_auc_score(label, scores), mrr_score(label, scores),
                                 ndcg_score(label, scores, 5), ndcg_score(label, scores, 10)))
    return dict(zip(('auc', 'mrr', 'ndcg5', 'ndcg10'), map(float, np.mean(measures, axis=0))),
                impressions=len(measures))


def encode_eval_news(args, encoder, features):
    return torch.cat([encoder(batch)[0] for batch in
                      torch.as_tensor(features, dtype=torch.long).split(args.batch_size * 4)]).numpy()


def run_local(args):
    if (args.market != 'MIND' or args.news_attributes != ['title'] or args.process_uet or args.process_bing):
        raise SystemExit('Local CPU mode requires --market MIND and title-only input.')
    if (min(args.epochs, args.batch_size, args.local_clients, args.local_train_limit,
            args.local_eval_limit, args.max_steps_per_epoch, args.user_log_length, args.npratio) < 1
            or not 0 < args.tmin <= args.tmax <= 1):
        raise SystemExit('Training limits and sizes must be positive and 0 < tmin <= tmax <= 1.')
    if args.client_schedule and args.uplink_policy == 'legacy':
        raise SystemExit('--client-schedule requires a controlled uplink policy.')
    if args.eval_each_round and args.mode != 'train_test':
        raise SystemExit('--eval-each-round requires --mode train_test.')
    args.enable_gpu = False
    args.enable_hvd = False
    args.debias = False
    args.model_type = 'bert'
    torch.set_num_threads(min(2, torch.get_num_threads()))
    random.seed(args.local_seed)
    np.random.seed(args.local_seed)
    torch.manual_seed(args.local_seed)
    tokenizer, models = make_models(args)
    data_root = Path(args.root_data_dir) / args.market
    output = Path(args.model_dir)
    checkpoint = output / 'local-fedkd.pt'
    report = {'config': vars(args), 'encoder': {'path': str(Path(args.public_bert).resolve()),
                                              'teacher_layers': models[0].teacher_layers,
                                              'student_layers': models[0].student_layers}}
    if args.uplink_policy != 'legacy' or args.eval_model:
        report['evaluation_protocol'] = {
            'model': args.eval_model or 'student',
            'user_encoder': 'client assigned by deterministic user hash',
        }
    validation = None
    if 'train' in args.mode:
        training = read_mind(data_root / args.train_date, args, tokenizer, args.local_train_limit)
        output.mkdir(parents=True, exist_ok=True)
        uplink = None
        layer_log = None
        if args.uplink_policy != 'legacy':
            from federated_uplink import StudentUplink

            uplink = StudentUplink(args)
            layer_log = output / 'layers.jsonl'
            layer_log.write_text('', encoding='utf-8')
            report['downlink_protocol'] = {
                'timing': 'round_start',
                'recipients': 'participating_clients',
                'payload': 'dense_trainable_shared_student_tensors',
                'includes_initial_round': True,
            }
        if args.eval_each_round:
            validation = read_mind(data_root / args.test_date, args, tokenizer, args.local_eval_limit)
        report['training'] = train_local(args, models, training, uplink=uplink,
                                         layer_log=layer_log, validation=validation)
        states = [model.state_dict() for model in models]
        if uplink is not None:
            states = {'client_model_state_dicts': states, 'uplink': uplink.checkpoint()}
        temporary = checkpoint.with_suffix('.pt.tmp')
        torch.save(states, temporary)
        temporary.replace(checkpoint)
    else:
        states = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if isinstance(states, dict):
            if states['uplink']['policy'] != args.uplink_policy:
                raise SystemExit('Use the checkpoint uplink policy when evaluating.')
            states = states['client_model_state_dicts']
        elif args.uplink_policy != 'legacy':
            raise SystemExit('Use --uplink-policy legacy when evaluating this checkpoint.')
        if len(states) != len(models):
            raise SystemExit('Use the same number of local clients for evaluation as for training.')
        for model, state in zip(models, states):
            model.load_state_dict(state)
    if 'test' in args.mode:
        if validation is None:
            validation = read_mind(data_root / args.test_date, args, tokenizer, args.local_eval_limit)
        report['evaluation'] = (report['training'][-1]['evaluation'] if args.eval_each_round
                                else evaluate_local(args, models, validation))
        logging.info('Local evaluation: %s', report['evaluation'])
    report_path = output / f'{args.mode}.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    logging.info('Saved local report to %s', report_path.resolve())
