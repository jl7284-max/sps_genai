from datasets import load_dataset

# Load Nectar dataset using streaming
dataset = load_dataset(
    "berkeley-nest/Nectar",
    split="train",
    streaming=True
)

# Take 1000 examples
samples = list(dataset.take(1000))

print("Number of samples:", len(samples))

# Inspect dataset structure
print("\nDataset fields:")
print(samples[0].keys())

# Inspect the first example
print("\nPrompt:")
print(samples[0]["prompt"])

print("\nFirst answer:")
print(samples[0]["answers"][0])