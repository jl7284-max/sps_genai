import torch
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

torch.manual_seed(42)

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")

# Load the fine-tuned Module 9 model
model_path = "module9_gpt2_sft"

tokenizer = AutoTokenizer.from_pretrained(
    model_path
)

model = AutoModelForCausalLM.from_pretrained(
    model_path
).to(device)

model.eval()

# Test questions
questions = [
    "What is machine learning?",
    "What is artificial intelligence?",
    "Why is education important?",
    "What is reinforcement learning?",
    "How does a neural network work?"
]

print("\n===== BEFORE RL TRAINING =====")

for question in questions:

    prompt = f"Human: {question}\n\nAssistant:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    print(f"\nQuestion: {question}")
    print(f"Response: {response}")

    print("-" * 50)