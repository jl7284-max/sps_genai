import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

torch.manual_seed(42)

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")

# Load GPT-2
model_name = "openai-community/gpt2"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name
).to(device)

model.config.pad_token_id = tokenizer.pad_token_id

# Load Nectar dataset
print("Loading Nectar dataset...")

dataset = load_dataset(
    "berkeley-nest/Nectar",
    split="train",
    streaming=True
)

samples = list(dataset.take(200))

print(f"Loaded {len(samples)} samples")

# Prepare training data
training_data = []

for sample in samples:

    prompt = sample["prompt"]

    answer = sample["answers"][0]

    if isinstance(answer, dict):
        answer = answer["answer"]

    text = (
        prompt.strip()
        + "\n"
        + answer.strip()
        + tokenizer.eos_token
    )

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].squeeze(0)
    attention_mask = encoded["attention_mask"].squeeze(0)

    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    training_data.append({
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    })

# DataLoader
train_loader = DataLoader(
    training_data,
    batch_size=2,
    shuffle=True
)

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-5
)

# Fine-tuning
model.train()
epochs = 1

for epoch in range(epochs):

    running_loss = 0.0

    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item()

        if (step + 1) % 10 == 0:
            print(
                f"Step {step + 1}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    average_loss = running_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Average Loss: {average_loss:.4f}"
    )

# Save fine-tuned model
model.save_pretrained("module9_gpt2_sft")
tokenizer.save_pretrained("module9_gpt2_sft")

print("GPT-2 fine-tuning completed successfully")
print("Model saved to module9_gpt2_sft")