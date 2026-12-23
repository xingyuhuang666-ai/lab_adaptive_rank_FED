import argparse
import utils
import logging


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
                        type=str,
                        default="train_test",
                        choices=['train', 'test', 'train_test'])
    parser.add_argument(
        "--root_data_dir",
        type=str,
        default=
        "adl://udc-c09.azuredatalakestore.net:443/local/RnR/users/v-jinyi/MSNPipeline/MultiLingle",
    )
    parser.add_argument("--market",
                        type=str,
                        default='pt-pt',
                        choices=[
                            'MIND', 'de-at', 'de-de', 'en-au', 'en-ca', 'en-gb',
                            'en-in', 'en-us', 'es-es', 'es-mx', 'fr-ca',
                            'fr-fr', 'it-it', 'pt-br', 'pt-pt'
                        ])
    parser.add_argument(
        "--train_date",
        type=str,
        default='2020-06-30',
    )
    parser.add_argument(
        "--test_date",
        type=str,
        default='2020-07-31',
    )
    parser.add_argument("--filename_pat", type=str, default="behaviors_*.tsv")
    parser.add_argument("--model_dir", type=str, default='./model')
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, help="samples per backward pass in single-process training")
    parser.add_argument("--gpu-count", type=int, choices=(1, 2), default=1)
    parser.add_argument("--npratio", type=int, default=1)
    parser.add_argument("--enable_gpu", type=utils.str2bool, default=True)
    parser.add_argument("--enable_hvd", type=utils.str2bool, default=True)
    parser.add_argument("--shuffle_buffer_size", type=int, default=10000)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--filter_num", type=int, default=0)
    parser.add_argument("--log_steps", type=int, default=1000)
    parser.add_argument("--tmin", type=float, default=0.95)
    parser.add_argument("--tmax", type=float, default=0.98)
    parser.add_argument("--local-cpu", action="store_true", help="run the local MIND experiment with public BERT")
    parser.add_argument("--public-bert", default="local_assets/bert-tiny", help="directory containing BERT SafeTensors and vocab")
    parser.add_argument("--local-clients", type=int, default=2)
    parser.add_argument("--local-train-limit", type=int, default=128, help="maximum train impressions on CPU")
    parser.add_argument("--local-eval-limit", type=int, default=128, help="maximum evaluation impressions on CPU")
    parser.add_argument("--local-student-layers", type=int, default=1)
    parser.add_argument("--local-seed", type=int, default=1234)
    parser.add_argument("--uplink-policy", choices=("legacy", "linear", "adaptive", "fixed", "dense"),
                        default="legacy", help="student update encoding and energy threshold policy")
    parser.add_argument("--client-schedule", help="JSON array of participating client IDs for each round")
    parser.add_argument("--adaptive-tau0", type=float, help="initial threshold (Large A: tmin, local: 0.90)")
    parser.add_argument("--adaptive-tau-min", type=float, default=0.80)
    parser.add_argument("--adaptive-tau-max", type=float, default=0.99)
    parser.add_argument("--adaptive-target", type=float, default=0.20)
    parser.add_argument("--adaptive-beta", type=float, default=0.80)
    parser.add_argument("--adaptive-eta", type=float, default=0.50)
    parser.add_argument("--adaptive-gamma", type=float, default=0.25)
    parser.add_argument("--adaptive-eps", type=float, default=1e-12)
    parser.add_argument("--eval-model", choices=("teacher", "student"),
                        help="scoring model, defaults to teacher for legacy runs and student otherwise")
    parser.add_argument("--eval-each-round", action="store_true",
                        help="evaluate every round of local train_test")

    # model training
    parser.add_argument("--epochs", type=int, help="total epochs including restored epochs (Large A: 3)")
    parser.add_argument("--teacher-lr", type=float, default=2e-6)
    parser.add_argument("--student-lr", type=float, default=5e-6)
    parser.add_argument("--resume", help="restore a completed single-process training epoch")
    parser.add_argument("--stop-after-epoch", type=int, help="stop after saving this epoch of the configured run")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--news_attributes",
        type=str,
        nargs='+',
        default=['title'],
        choices=['title', 'abstract', 'body', 'category', 'domain', 'subcategory'])
    parser.add_argument("--process_uet", type=utils.str2bool, default=False)
    parser.add_argument("--process_bing", type=utils.str2bool, default=False)
       
    parser.add_argument("--num_words_title", type=int, default=24)
    parser.add_argument("--num_words_abstract", type=int, default=50)
    parser.add_argument("--num_words_body", type=int, default=50)
    parser.add_argument("--num_words_uet", type=int, default=16)
    parser.add_argument("--num_words_bing", type=int, default=26)
    parser.add_argument(
        "--user_log_length",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--user_bing_length",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--user_uet_length",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--word_embedding_dim",
        type=int,
        default=768,
    )
    parser.add_argument(
        "--glove_embedding_path",
        type=str,
        default='/feeds-nfs/data/v-jinyi/glove.840B.300d.txt',
    )
    parser.add_argument(
        "--muse_embedding_dir",
        type=str,
        default='/feeds-nfs/data/v-leiyu/MUSE',
    )
    parser.add_argument("--embedding_source",
                        type=str,
                        default='random',
                        choices=['glove', 'muse', 'random'])
    parser.add_argument("--freeze_embedding",
                        type=utils.str2bool,
                        default=False)
    parser.add_argument("--use_padded_news_embedding",
                        type=utils.str2bool,
                        default=False)
    parser.add_argument("--padded_news_different_word_index",
                        type=utils.str2bool,
                        default=False)
    parser.add_argument("--debias", type=utils.str2bool, default=True)
    parser.add_argument(
        "--news_dim",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--news_query_vector_dim",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--user_query_vector_dim",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--num_attention_heads",
        type=int,
        default=20,
    )
    parser.add_argument("--user_log_mask", type=utils.str2bool, default=True)
    parser.add_argument("--mask_uet_bing_rate", type=float, default=0.5)
    parser.add_argument("--drop_rate", type=float, default=0.2)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--max_steps_per_epoch", type=int, help="optional per-client batch cap (Large A: all batches)")

    parser.add_argument(
        "--load_ckpt_name",
        type=str,
        default=None,
        help="choose which ckpt to load and test"
    )
    # share
    parser.add_argument("--title_share_encoder", type=utils.str2bool, default=False)

    # pretrain
    parser.add_argument("--use_pretrain_news_encoder", type=utils.str2bool, default=False)
    parser.add_argument("--pretrain_news_encoder_path", type=str, default=".")
    
    # uet add method
    parser.add_argument(
        "--uet_agg_method", 
        type=str, 
        default='attention', 
        choices=['sum', 'attention', 'weighted-sum'])

    # turing
    parser.add_argument("--model_type", default="tnlrv3", type=str)
    parser.add_argument("--student-layers", type=int, choices=range(1, 12), default=4)
    parser.add_argument("--apply_turing", type=utils.str2bool, default=True)
    parser.add_argument("--do_lower_case", type=utils.str2bool, default=True)
    parser.add_argument("--model_name_or_path", default="../Turing/unilm2-base-uncased.bin", type=str,
                        help="Path to pre-trained model or shortcut name. ")
    parser.add_argument("--config_name", default="../Turing/unilm2-base-uncased-config.json", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="../Turing/unilm2-base-uncased-vocab.txt", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")

    args = parser.parse_args()
    large_adaptive = (args.mode == 'train' and not args.local_cpu
                      and not args.enable_hvd and args.uplink_policy == 'adaptive')
    if args.epochs is None:
        args.epochs = 3 if large_adaptive else 1
    if args.adaptive_tau0 is None:
        args.adaptive_tau0 = args.tmin if large_adaptive else 0.90
    if args.max_steps_per_epoch is None and not large_adaptive:
        args.max_steps_per_epoch = 1000000

    logging.info(args)
    return args


if __name__ == "__main__":
    args = parse_args()
