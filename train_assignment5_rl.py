import torch
import torch.nn.functional as F

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

from helper_lib.reward import training_reward
from helper_lib.reward import format_reward


torch.manual_seed(42)

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}")

model_path = "module9_gpt2_sft"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_path
)

tokenizer.pad_token = tokenizer.eos_token

# Load trainable policy model
model = AutoModelForCausalLM.from_pretrained(
    model_path
).to(device)

# Load frozen reference model
reference_model = AutoModelForCausalLM.from_pretrained(
    model_path
).to(device)

reference_model.eval()

for param in reference_model.parameters():
    param.requires_grad_(False)

model.eval()

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-6,
    weight_decay=0.0
)

questions = [
    "What is deep learning?",
    "Why is data important?",
    "What is a computer?",
    "How does technology help people?",
    "What is a database?",
    "Why is exercise important?",
    "What is cloud computing?",
    "How can people learn programming?",
    "What is natural language processing?",
    "Why is teamwork important?"
]

num_episodes = 100
max_new_tokens = 40
kl_beta = 0.1

baseline = 0.0

reward_history = []
format_history = []

print("\n===== RL TRAINING STARTED =====")

for episode in range(num_episodes):

    question = questions[
        torch.randint(len(questions), (1,)).item()
    ]

    prompt = f"Human: {question}\n\nAssistant:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    input_length = inputs["input_ids"].shape[1]

    # Generate response
    with torch.no_grad():

        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = generated[
        :, input_length:
    ]

    response = tokenizer.decode(
        generated_tokens[0],
        skip_special_tokens=True
    ).strip()

    # Calculate reward
    reward = training_reward(response)

    reward_history.append(reward)

    format_history.append(
        int(format_reward(response) == 5.0)
    )

    advantage = reward - baseline

    baseline = (
        0.9 * baseline
        + 0.1 * reward
    )

    attention_mask = torch.ones_like(
        generated
    )

    optimizer.zero_grad()

    # Current policy
    outputs = model(
        input_ids=generated,
        attention_mask=attention_mask
    )

    logits = outputs.logits[
        :, input_length - 1:-1, :
    ]

    log_probs = F.log_softmax(
        logits,
        dim=-1
    )

    selected_log_probs = log_probs.gather(
        dim=-1,
        index=generated_tokens.unsqueeze(-1)
    ).squeeze(-1)

    # Frozen reference policy
    with torch.no_grad():

        reference_outputs = reference_model(
            input_ids=generated,
            attention_mask=attention_mask
        )

        reference_logits = reference_outputs.logits[
            :, input_length - 1:-1, :
        ]

        reference_log_probs = F.log_softmax(
            reference_logits,
            dim=-1
        )

    # KL regularization
    kl_loss = (
        log_probs.exp()
        * (log_probs - reference_log_probs)
    ).sum(dim=-1).mean()

    # REINFORCE loss
    policy_loss = (
        -selected_log_probs.mean()
        * advantage
    )

    # Final loss
    loss = policy_loss + kl_beta * kl_loss

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    # Training progress
    if (episode + 1) % 10 == 0:

        average_reward = sum(
            reward_history[-10:]
        ) / 10

        format_rate = sum(
            format_history[-10:]
        ) / 10

        print(
            f"Episode {episode + 1}/{num_episodes}, "
            f"Reward: {reward:.4f}, "
            f"Average Reward: {average_reward:.4f}, "
            f"KL: {kl_loss.item():.4f}, "
            f"Format Rate: {format_rate:.0%}",
            flush=True
        )

        print(f"Question: {question}")
        print(f"Response: {response}\n")

# Save model
model.save_pretrained(
    "assignment5_gpt2_rl"
)

tokenizer.save_pretrained(
    "assignment5_gpt2_rl"
)

print("RL post-training completed successfully")
print("Model saved to assignment5_gpt2_rl")