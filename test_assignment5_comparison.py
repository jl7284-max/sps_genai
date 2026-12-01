import gc
import torch

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from helper_lib.reward import format_reward

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

questions = [
    "What is machine learning?",
    "What is artificial intelligence?",
    "Why is education important?",
    "What is reinforcement learning?",
    "How does a neural network work?"
]


def evaluate_model(model_path, title):

    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path
    )

    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path
    ).to(device)

    model.eval()

    correct = 0
    total = 0

    print(f"\n===== {title} =====")

    for question in questions:

        prompt = f"Human: {question}\n\nAssistant:"

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(device)

        for trial in range(10):

            with torch.no_grad():

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=40,
                    do_sample=True,
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=tokenizer.eos_token_id
                )

            generated_tokens = outputs[
                0, inputs["input_ids"].shape[1]:
            ]

            response = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            ).strip()

            reward = format_reward(response)

            correct += int(reward == 5.0)
            total += 1

            if trial == 0:
                print(f"\nQuestion: {question}")
                print(f"Response: {response}")
                print(f"Reward: {reward}")

    rate = correct / total

    print(f"\nCorrect Format: {correct}/{total}")
    print(f"Format Rate: {rate:.2%}")

    del model
    gc.collect()

    if device == "mps":
        torch.mps.empty_cache()

    return rate


before_rate = evaluate_model(
    "module9_gpt2_sft",
    "BEFORE RL"
)

after_rate = evaluate_model(
    "assignment5_gpt2_rl",
    "AFTER RL"
)

print("\n===== FINAL COMPARISON =====")

print(f"Before RL: {before_rate:.2%}")
print(f"After RL: {after_rate:.2%}")

print(
    f"Improvement: "
    f"{(after_rate - before_rate) * 100:.2f} "
    "percentage points"
)