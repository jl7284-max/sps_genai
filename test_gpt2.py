import torch
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")

model_name = "openai-community/gpt2"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

tokenizer.pad_token = tokenizer.eos_token

# Load pretrained GPT-2
model = AutoModelForCausalLM.from_pretrained(
    model_name
).to(device)

model.eval()

print("GPT-2 loaded successfully")

# Test text generation
prompt = "Question: What is machine learning?\nAnswer:"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nGenerated text:")
print(generated_text)