import argparse

from cityomni.train.common import add_stage_arguments, run_mixed_stage_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_stage_arguments(
        parser,
        require_init_checkpoint=False,
        default_max_steps=4000,
        default_eval_interval=250,
        default_eval_batches=32,
        default_batch_size=8,
        default_grad_accum=2,
        default_lr=1e-4,
        default_lora_lr=1e-4,
        default_flow_lr=5e-4,
        default_weight_decay=0.01,
        default_warmup_steps=200,
        default_grad_clip=1.0,
        default_sp_weight=1.0,
        default_flow_weight=2.0,
        default_ce_weight=0.0,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_mixed_stage_training(
        stage_name='stage2_pretrain',
        args=args,
        output_type='full',
        use_instruction=False,
        freeze_llm=False,
    )


if __name__ == '__main__':
    main()
