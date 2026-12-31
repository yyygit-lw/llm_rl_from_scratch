import torch


def compute_advantage(rewards):
    baseline = rewards.mean()

    advantages = rewards - baseline

    return advantages


def compute_policy_gradient(logits, action, weight):

    logits = logits.detach().clone().requires_grad_(True)

    log_probs = torch.log_softmax(logits, dim=-1)

    selected_log_prob = log_probs[action]

    loss = -weight * selected_log_prob

    loss.backward()

    return logits.grad


if __name__ == "__main__":

    logits = torch.tensor([1.0, 1.0, 1.0])

    actions = torch.tensor([1, 0, 2, 1])

    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])

    advantages = compute_advantage(rewards)

    reward_gradients = []
    advantage_gradients = []

    for i in range(len(actions)):

        action = actions[i].item()

        reward = rewards[i]
        advantage = advantages[i]

        # 使用原始 Reward
        reward_grad = compute_policy_gradient(
            logits, action, reward
        )

        # 使用 Advantage
        advantage_grad = compute_policy_gradient(
            logits, action, advantage
        )

        reward_gradients.append(reward_grad)
        advantage_gradients.append(advantage_grad)

        print(f"========== Sample {i + 1} ==========")

        print("Action:", action)
        print("Reward:", reward.item())
        print("Advantage:", advantage.item())

        print("Reward Gradient:", reward_grad)
        print("Advantage Gradient:", advantage_grad)

    # 将四个样本的梯度堆叠起来
    reward_gradients = torch.stack(reward_gradients)

    advantage_gradients = torch.stack(advantage_gradients)

    # 计算平均梯度
    mean_reward_gradient = reward_gradients.mean(dim=0)

    mean_advantage_gradient = advantage_gradients.mean(dim=0)

    print("========== Final Result ==========")

    print("Mean Reward Gradient:", mean_reward_gradient)

    print("Mean Advantage Gradient:", mean_advantage_gradient)