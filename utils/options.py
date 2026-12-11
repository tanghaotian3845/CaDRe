import argparse


def get_args():
    parser = argparse.ArgumentParser(description="CaDRe Args")
    ######################## general settings ########################
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--name", default="CaDRe", help="experiment name to save")
    parser.add_argument("--output_dir", default="run_logs")
    parser.add_argument("--log_period", type=int, default=100)
    parser.add_argument("--eval_period", type=int, default=1)
    parser.add_argument("--val_dataset", default="test")  # use val set when evaluate, if test use test set
    parser.add_argument("--resume", default=False, action='store_true')
    parser.add_argument("--resume_ckpt_file", default="", help='resume from ...')
    parser.add_argument("--seed", type=int, default=1)

    ######################## model general settings ########################
    parser.add_argument("--model_path", default="/root/paddlejob/workspace/tanghaotian/lab/model/Qwen3-VL-Embedding-2B")
    parser.add_argument("--instruction", default="Represent this input for text-to-image person retrieval.")
    parser.add_argument("--temperature", type=float, default=0.02, help="initial temperature of the learnable logit scale")
    parser.add_argument("--img_aug", default=False, action='store_true', help="IRRA flip / pad-crop / random erasing")
    parser.add_argument("--tre_dim", type=int, default=1024, help="TRE embedding dimension")
    parser.add_argument("--tre_text_tokens", type=int, default=88,
                        help="caption tokens the text TRE head pools, ranked by readout attention")
    parser.add_argument("--no_gradient_checkpointing", default=False, action='store_true')

    ######################## input settings ########################
    parser.add_argument("--img_size", type=int, nargs=2, default=(768, 256), metavar=("H", "W"))
    parser.add_argument("--text_length", type=int, default=112, help="instruction + caption, in tokens")

    ######################## solver ########################
    parser.add_argument("--optimizer", type=str, default="AdamW", help="[AdamW]")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--tre_lr_factor", type=float, default=3.0, help="lr factor for the TRE heads")
    parser.add_argument("--weight_decay", type=float, default=0.01)

    ######################## scheduler ########################
    parser.add_argument("--num_epoch", type=int, default=16)
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)

    ######################## dataset ########################
    parser.add_argument("--dataset_name", default="CUHK-PEDES", help="[CUHK-PEDES, ICFG-PEDES, RSTPReid]")
    parser.add_argument("--sampler", default="lib", help="lib (look-alike identity batching) or random")
    parser.add_argument("--num_instance", type=int, default=4, help="K, pairs per identity in a look-alike group")
    parser.add_argument("--lib_ratio", type=float, default=0.5, help="rho, share of look-alike batches")
    parser.add_argument("--lib_pool", type=int, default=2, help="neighbours come from the Top-(pool * (P - 1)) identities")
    parser.add_argument("--lib_mode", default="knn", choices=("knn", "random"),
                        help="random keeps the P x K layout but groups random identities (control)")
    parser.add_argument("--lib_space", default="fused", choices=("fused", "global"),
                        help="readout space the identity bank lives in")
    parser.add_argument("--root_dir", default="/root/paddlejob/workspace/tanghaotian/lab/data")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after N iterations")
    parser.add_argument("--test", dest='training', default=True, action='store_false')

    args = parser.parse_args()
    args.img_size = list(args.img_size)

    return args
