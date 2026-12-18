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

## Resume the single-process MIND baseline

Use `run.py --mode train --enable_hvd false --debias false` with the MIND dataset, its four `behaviors_client_*.tsv` files, and the title-only UniLM v2 configuration from the baseline. Use `--filename_pat "behaviors_client_*.tsv"` for the four shards and `--model_dir` for this run's results. The compatible TNLRv3 loader and model files must be available for `--model_type tnlrv3`.

Each completed epoch writes an atomic `epoch-N.pt` containing all four models, Adam states, random-number states, configuration and training history. The training report is also available in `training.json`. After an interruption, rerun the same command and add `--resume path/to/epoch-N.pt`. Keep the original `--epochs` value so the energy threshold follows the same schedule. Training resumes at epoch `N+1`. An interruption within an epoch restarts that epoch from the preceding checkpoint.

For a planned stop or a two-run smoke check, add `--stop-after-epoch 1` to the first command and omit it when resuming. This preserves the configured total epoch count. Older weights-only checkpoints can still be used for evaluation. Full training recovery requires a checkpoint produced by this entry point.


