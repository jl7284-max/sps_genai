def format_reward(response):
    response = response.strip()

    if response.endswith("."):
        return 5.0

    return 0.0


def training_reward(response):
    response = response.strip()

    if not response:
        return -5.0

    reward = format_reward(response)

    words = response.lower().split()

    # Penalize short responses
    if len(words) < 8:
        reward -= 3.0

    # Penalize repetitive responses
    if words:
        unique_ratio = len(set(words)) / len(words)

        if unique_ratio < 0.5:
            reward -= 3.0

    return reward