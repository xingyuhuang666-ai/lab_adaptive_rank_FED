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



