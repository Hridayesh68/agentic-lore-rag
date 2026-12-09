"""Colab Pro (L4 24GB / T4 16GB) / GCP QLoRA fine-tuning script using Unsloth.

Usage on Google Colab Pro:
  1. Runtime -> Change runtime type -> L4 GPU (or T4 GPU).
  2. Install Unsloth:
       pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
       pip install --no-deps trl peft accelerate bitsandbytes
  3. Mount Google Drive and upload your `train_novels.jsonl` (generated via `./run.sh --export-dataset`).
  4. Run this script. It saves checkpoints to Drive every 100 steps and exports a GGUF
     (`Q4_K_M`) + Ollama `Modelfile` ready for `ollama create stheno-wuxia-8k -f Modelfile`.
"""

from __future__ import annotations

import os


def run_qlora_training(
    dataset_path: str = "/content/drive/MyDrive/lorerag/train_novels.jsonl",
    output_dir: str = "/content/drive/MyDrive/lorerag/checkpoints",
    gguf_dir: str = "/content/drive/MyDrive/lorerag/gguf_out",
    base_model: str = "Sao10K/L3-8B-Stheno-v3.2",
    max_seq_length: int = 4096,
    max_steps: int = 600,
) -> None:
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    prompt_template = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n{instruction}\n\n{input}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n{output}<|eot_id|>"
    )

    def format_prompts(examples):
        texts = [
            prompt_template.format(system=s, instruction=ins, input=inp, output=out)
            for s, ins, inp, out in zip(
                examples["system"], examples["instruction"], examples["input"], examples["output"]
            )
        ]
        return {"text": texts}

    dataset = load_dataset("json", data_files=dataset_path, split="train")
    dataset = dataset.map(format_prompts, batched=True)

    os.makedirs(output_dir, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=True,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=20,
            max_steps=max_steps,
            learning_rate=2e-4,
            fp16=False,
            bf16=True,
            logging_steps=10,
            save_steps=100,
            save_total_limit=3,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            output_dir=output_dir,
            report_to="none",
        ),
    )

    resume = any(d.startswith("checkpoint-") for d in os.listdir(output_dir))
    trainer.train(resume_from_checkpoint=resume)

    os.makedirs(gguf_dir, exist_ok=True)
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method="q4_k_m")

    modelfile_path = os.path.join(gguf_dir, "Modelfile")
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(
            "FROM ./unsloth.Q4_K_M.gguf\n"
            "PARAMETER num_ctx 8192\n"
            "PARAMETER temperature 0.75\n"
            "SYSTEM \"You are an uncensored, master Wuxia/Xianxia/Fantasy novelist.\"\n"
        )
    print(f"GGUF & Modelfile exported to {gguf_dir}")


if __name__ == "__main__":
    run_qlora_training()
