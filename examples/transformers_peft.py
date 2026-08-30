"""Example: checking a Hugging Face + PEFT LoRA fine-tune with Ferret.

Requires the optional extras:

    pip install "ferret-verify[transformers,peft]"

This is illustrative, not a golden-path CI example (transformers/peft were not installed in
the environment this repository was built in — see docs/compatibility.md) — the core checks
it calls (`check_adapter_targets`, `check_trainable_parameters`, `run_smoke`) are fully tested
in tests/unit and tests/regression without these dependencies, using duck-typed fakes.
"""

from __future__ import annotations


def main() -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            "This example needs the optional extras: "
            'pip install "ferret-verify[transformers,peft]"\n'
            f"Missing: {e.name}"
        ) from e

    from ferret.checks.adapter import check_adapter_targets
    from ferret.checks.base import CheckContext
    from ferret.checks.model import check_trainable_parameters
    from ferret.config import FerretConfig
    from ferret.probes.learning import run_smoke

    model_name = "sshleifer/tiny-gpt2"  # a genuinely tiny model, safe for a quick local check
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(model_name)

    lora_config = LoraConfig(target_modules=["c_attn"], r=4, lora_alpha=8)
    model = get_peft_model(base_model, lora_config)

    config = FerretConfig.default()
    config.training.expected_trainable_patterns = ["lora"]

    ctx = CheckContext(config=config, tokenizer=tokenizer, model=model)
    for finding in check_adapter_targets(ctx) + check_trainable_parameters(ctx):
        print(f"[{finding.status.upper()}] [{finding.code}] {finding.message}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def step_fn(model, batch):
        outputs = model(**batch, labels=batch["input_ids"])
        return outputs.loss

    text = ["Ferret checks whether your model actually learned anything." for _ in range(4)]
    encoded = tokenizer(text, return_tensors="pt", padding=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batches = [encoded for _ in range(5)]

    result = run_smoke(model, optimizer, batches, step_fn, zero_supervision_ok=True)
    for finding in result.findings:
        print(f"[{finding.status.upper()}] [{finding.code}] {finding.message}")


if __name__ == "__main__":
    main()
