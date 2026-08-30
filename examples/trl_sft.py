"""Example: monitoring a TRL SFTTrainer run with Ferret.

Requires the optional extra:

    pip install "ferret-verify[trl]"

TRL's SFTTrainer builds on the standard `transformers.Trainer`, which itself uses a normal
`torch.optim.Optimizer` internally — so `ferret.monitor()` observes it transparently with no
TRL-specific integration required (see `ferret.integrations.trl` for what *is* TRL-specific
and not yet implemented: dataset-format checks like `dataset_text_field`/packing).
"""

from __future__ import annotations


def main() -> None:
    try:
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        raise SystemExit(
            "This example needs the optional extras: "
            'pip install "ferret-verify[trl,transformers,datasets]"\n'
            f"Missing: {e.name}"
        ) from e

    from ferret import monitor

    model_name = "sshleifer/tiny-gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)

    dataset = Dataset.from_dict(
        {"text": ["Ferret catches silent training bugs." for _ in range(16)]}
    )

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir="/tmp/ferret-trl-example",
            max_steps=10,
            per_device_train_batch_size=2,
            report_to=[],
            use_cpu=True,  # transformers' TrainingArguments otherwise assumes bf16+GPU
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    with monitor(output_dir=".ferret/runs/trl-example"):
        trainer.train()

    print("Report written to .ferret/runs/trl-example/report.json")


if __name__ == "__main__":
    main()
