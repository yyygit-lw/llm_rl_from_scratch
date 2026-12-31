"""
            初始化模型参数 θ
                    │
                    ▼
          Policy Forward 前向传播
                    │
                    ▼
           得到动作概率分布 πθ
                    │
                    ▼
           Sampling 随机采样
                    │
                    ▼
             执行动作 Action
                    │
                    ▼
          Environment 返回 Reward
                    │
                    ▼
           计算 Policy Loss
                    │
                    ▼
             Loss.backward()
                    │
                    ▼
              更新模型参数
                    │
                    └────────── 循环
"""
import torch

def reward_function(actions):
    """
    根据采样动作计算奖励。

    A -> 0
    B -> 1
    C -> 0
    """

    rewards = (actions == 1).float()

    return rewards

def sample_actions(log_probs, batch_size):
    """
    根据当前策略进行随机采样。
    """

    with torch.no_grad():

        probs = log_probs.exp()

        actions = torch.multinomial(
            probs,
            num_samples=batch_size,
            replacement=True
        )

    return actions

def compute_policy_loss(log_probs,actions,rewards):
    """
        计算 REINFORCE Policy Loss。
    """
    selected_actions = log_probs[actions]
    loss = -(selected_actions * rewards).mean()
    return loss

def train():
    torch.manual_seed(42)

    learning_rate = 0.1
    batch_size = 32
    num_steps = 200

    logits = torch.tensor(
        [0.0, 0.0, 0.0],
        requires_grad=True
    )

    for step in range(num_steps):

        log_probs = torch.log_softmax(logits,dim = -1)
        actions = sample_actions(log_probs,batch_size)
        rewards = reward_function(actions)
        loss = compute_policy_loss(log_probs,actions,rewards)

        loss.backward()

        with torch.no_grad():
            logits-=learning_rate * logits.grad
            logits.grad.zero_()

        if step % 10 == 0:

            with torch.no_grad():

                probs = torch.softmax(logits, dim=-1)

                mean_reward = rewards.mean().item()

                print(
                    f"Step: {step:3d} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Reward: {mean_reward:.4f} | "
                    f"P(A): {probs[0].item():.4f} | "
                    f"P(B): {probs[1].item():.4f} | "
                    f"P(C): {probs[2].item():.4f}"
                )
    print("\nFinal logits:")
    print(logits.detach())

    print("\nFinal probabilities:")
    print(torch.softmax(logits.detach(), dim=-1))

if __name__ == "__main__":
    train()