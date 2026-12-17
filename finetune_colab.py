# ==========================================================================
# Student Assistant - LoRA Fine-Tuning Script (for Google Colab)
# ==========================================================================
# HOW TO USE:
# 1. Go to https://colab.research.google.com and create a new notebook.
# 2. Runtime -> Change runtime type -> select "T4 GPU" (free tier).
# 3. Copy each "# %%" section below into its own Colab cell, in order.
#    (Or just paste the whole file into one cell - it will run top to bottom.)
# 4. Upload your training data JSON file when prompted in the data cell
#    (or edit TRAINING_DATA_PATH to point at a file you've uploaded).
# 5. Run all cells. Fine-tuning ~500 examples on an 8B model takes roughly
#    10-30 minutes on a free T4.
# 6. At the end, the script exports a GGUF file you can load into Ollama.
# ==========================================================================

# %% [1] Install dependencies (Colab cell)
"""
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps trl peft accelerate bitsandbytes
"""

# %% [2] Load base model
from unsloth import FastLanguageModel
import torch

MAX_SEQ_LENGTH = 2048
BASE_MODEL = "unsloth/llama-3.1-8b-instruct-bnb-4bit"  # small, fast, free-tier friendly
# Other good options:
#   "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
#   "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,          # auto-detect
    load_in_4bit=True,   # quantized, fits on a free T4
)

# %% [3] Add LoRA adapters (this is the part that actually gets trained)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                       # LoRA rank - higher = more capacity, slower
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# %% [4] Load and format your training data
import json
from datasets import Dataset

TRAINING_DATA_PATH = "sample_training_data.json"  # upload your file and update this path

with open(TRAINING_DATA_PATH, "r") as f:
    raw_data = json.load(f)

SYSTEM_PROMPT = (
    "You are a patient, encouraging study tutor. Guide students with hints "
    "and step-by-step reasoning instead of giving final answers immediately. "
    "Adapt explanations to the student's level."
)

def format_example(example):
    text = (
        f"<|start_header_id|>system<|end_header_id|>\n\n{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{example['instruction']}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{example['output']}<|eot_id|>"
    )
    return {"text": text}

dataset = Dataset.from_list(raw_data).map(format_example)
print(f"Loaded {len(dataset)} training examples")
print(dataset[0]["text"][:500])  # sanity check the formatting

# %% [5] Train
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=3,          # increase if you have more data (500+)
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
    ),
)

trainer_stats = trainer.train()

# %% [6] Quick test before exporting
FastLanguageModel.for_inference(model)

test_prompt = (
    f"<|start_header_id|>system<|end_header_id|>\n\n{SYSTEM_PROMPT}<|eot_id|>"
    f"<|start_header_id|>user<|end_header_id|>\n\nCan you just give me the answer to 4x - 8 = 20?<|eot_id|>"
    f"<|start_header_id|>assistant<|end_header_id|>\n\n"
)
inputs = tokenizer([test_prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=200, use_cache=True)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])

# %% [7] Export as GGUF for Ollama
# This saves a quantized .gguf file you can download and load into Ollama.
model.save_pretrained_gguf(
    "student_tutor_model",
    tokenizer,
    quantization_method="q4_k_m",   # good balance of size/quality
)

# After this finishes, look in the Colab file browser (left sidebar) for:
#   student_tutor_model/*.gguf
# Right-click -> Download it to your laptop.

# %% [8] (Alternative) Push straight to Hugging Face Hub instead of downloading
"""
model.push_to_hub_gguf(
    "your-username/student-tutor-model",
    tokenizer,
    quantization_method="q4_k_m",
    token="your-hf-token",
)
"""
