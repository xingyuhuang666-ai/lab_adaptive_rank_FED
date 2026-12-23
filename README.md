# FedKD

1. Environment Requirements
* Ubuntu 16.04
* Anaconda with Python 3.6.9
* CUDA 10.0
* JAVA jdk1.8.0_121 
* Hadoop 2.9.2-SNAPSHOT
* Horovod 0.19.5

Note: The complete python package list of our environment is included in the requirements.txt.
The installation may need several minutes if there is no environmental conflicts.

2. Hardware requirements
Needs a server with at least one Tesla V100 GPU, while a larger number of GPUs (e.g., 4) is preferred.

3. Training and Testing
* Download datasets and pretrained language models from their original sources
* Change the path names and data file names. If you have K GPUs, need to split the entire training data into K folds.
* Execute "sh run.sh"

Note: The logs at the training stage will show the training loss and accuracy. Logs at the test stage will show the test results. The sample codes usually run for a few minutes. The name "tnlrv3" in code is an alias of UniLM v2. At the current stage, it is available internally in Microsoft. It is suggested to use UniLM (v1) or other pretrained language models such as BERT and RoBERTa which are directly accessable on Huggingface APIs.

## Windows CPU check

Run from the `fedkd_office` directory with the local `.venv`. Set `--public-bert` to a directory containing the public BERT `config.json`, `vocab.txt`, and `model.safetensors`. The local setup uses Google's two-layer BERT checkpoint at `local_assets/bert-tiny` and initializes a one-layer student from it.

After acquiring MIND-small from its official source, place `news.tsv` and `behaviors.tsv` under both `local_assets/MIND/train` and `local_assets/MIND/dev`. Run a bounded local check with:

```powershell
.\.venv\Scripts\python.exe run.py --local-cpu --mode train_test --market MIND --root_data_dir local_assets --train_date train --test_date dev --model_dir ../progress/fedkd/result/official_cpu/mind_small_check --epochs 3 --batch_size 4 --user_log_length 8 --num_words_title 16 --max_steps_per_epoch 4 --local-train-limit 128 --local-eval-limit 128
```

The `train_test.json` report contains per-round loss and simulated tensor payload bytes, followed by teacher AUC, MRR and nDCG on the labeled dev impressions. `--mode test` reloads `local-fedkd.pt` from the same output directory. Use the same model and input settings as in the training run. This CPU configuration keeps the published recommendation model and distillation losses and uses local user-based client splits.

## Local adaptive uplink comparison

From `adaptive_rank`, put MINDsmall under `local_assets/MINDsmall/MIND/{train,dev}` and run a paired CPU check:

```powershell
$out = 'local_runs/adaptive_pair'
New-Item -ItemType Directory -Force $out | Out-Null
$schedule = Join-Path $out 'schedule.json'
Set-Content -LiteralPath $schedule -Encoding Ascii -Value '[[0,1],[1,2],[0,3]]'
$common = @('--local-cpu', '--market', 'MIND', '--root_data_dir', 'local_assets/MINDsmall',
    '--train_date', 'train', '--test_date', 'dev', '--public-bert', 'local_assets/bert-tiny',
    '--epochs', '3', '--batch_size', '4', '--npratio', '4', '--user_log_length', '8',
    '--num_words_title', '16', '--max_steps_per_epoch', '1', '--local-train-limit', '96',
    '--local-eval-limit', '32', '--local-clients', '4', '--local-seed', '3456',
    '--tmin', '0.90', '--client-schedule', $schedule)
foreach ($policy in @('linear', 'adaptive')) {
    $model = Join-Path $out $policy
    & '.venv/Scripts/python.exe' -B run.py @common --mode train_test --uplink-policy $policy --eval-each-round --model_dir $model
    if ($LASTEXITCODE) { throw "Training failed for $policy" }
    & '.venv/Scripts/python.exe' -B run.py @common --mode test --uplink-policy $policy --model_dir $model
    if ($LASTEXITCODE) { throw "Evaluation failed for $policy" }
}
```

Both policies use the same two-factor wire encoding and per-client error feedback. `linear` schedules the energy threshold from `--tmin` to `--tmax`, and `adaptive` uses each layer's residual history. Use `--adaptive-gamma 0` for the trend ablation. The local schedule makes client 0 skip round 2 and return in round 3. Evaluation uses the shared student news encoder and the user encoder of the client assigned by a deterministic user hash. See `layers.jsonl` for per-layer thresholds and bytes, `train_test.json` for training and per-round metrics, and `test.json` for checkpoint reload evaluation.

In `layers.jsonl`, `energy_threshold` is the threshold used for the current upload. `next_participation_round` identifies the next scheduled round for that client. For `linear` and `fixed`, `next_threshold` is the threshold for that round and is `null` when the client has no further scheduled participation. For `adaptive`, it is the feedback value carried forward to the client's next participation. The checkpoint's per-layer `threshold` stores the same value as `next_threshold`.

`downlink_tensor_bytes` estimates the bytes to send one uncompressed copy of the shared trainable student tensors to each client selected at the start of that round, including round 1. It counts tensor data only. The local evaluation and checkpoint copies are outside this tally. Use `cumulative_uplink_bytes` for the main communication budget.

## MINDlarge adaptive training and resume

Run from the project directory with the server environment and UniLM v2/TNLRv3 assets used by the FedKD₂ baseline. The command below expects four `behaviors_client_*.tsv` files and `news.tsv` under `local_assets/mindlarge_fedkd/MIND/train`. Set `CUDA_VISIBLE_DEVICES` to the two GPUs assigned to this run, in a fixed order for training and resume.

```bash
python_path=.venv-office/bin/python
model=local_assets/unilm2-base-uncased
output=../progress/fedkd/result/mindlarge_adaptive_seed3456
args=(
  --mode train --market MIND --root_data_dir local_assets/mindlarge_fedkd
  --train_date train --filename_pat 'behaviors_client_*.tsv'
  --model_type tnlrv3 --model_name_or_path "$model/unilm2-base-uncased.bin"
  --config_name "$model/config.json" --tokenizer_name "$model"
  --student-layers 2 --enable_gpu true --gpu-count 2 --enable_hvd false
  --debias false --epochs 3 --batch_size 32 --micro-batch-size 4 --npratio 4
  --drop_rate 0.2 --local-seed 3456 --teacher-lr 2e-6 --student-lr 5e-6
  --tmin 0.95 --tmax 0.98 --uplink-policy adaptive --model_dir "$output"
)
"$python_path" run.py "${args[@]}"
```

An epoch reads all training batches from the four shards, aggregates once and saves `epoch-N.pt`. `training.json` records client step counts, communication bytes and adaptive uplink statistics. The adaptive uplink starts at `--tmin` by default and uses the saved residual and threshold for each client and layer on the next epoch. The downlink uses the FedKD₂ linear schedule.

To stop cleanly after epoch 1, add `--stop-after-epoch 1` to the first command. To resume after epoch 1, run the same configuration with the same output directory:

```bash
"$python_path" run.py "${args[@]}" --resume "$output/epoch-1.pt"
```

Use the latest complete A checkpoint for resume. The checkpoint saves all client models, optimizer states, random number states and uplink feedback. An interruption during an epoch restarts that epoch from the last completed checkpoint. Keep `--epochs 3` for the entire run and reserve space for each checkpoint.



