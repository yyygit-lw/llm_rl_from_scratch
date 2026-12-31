import torch

def softmax(logits):
    shifted_logits = logits - logits.max(dim = -1,keepdim = True).values
    exp_logits = torch.exp(shifted_logits)
    return exp_logits / exp_logits.sum(dim = -1,keepdim = True)

def manual_policy_gradient(logits,action,reward):
    probs = softmax(logits)
    one_hot = torch.zeros_like(probs)
    one_hot[action] = 1.0
    gradient = reward *(probs-one_hot)

    return gradient

def autograd_policy_gradient(logits, action, reward):
    logits = logits.detach().clone().requires_grad_(True)

    log_probs = torch.log_softmax(logits, dim=-1)

    loss = -reward * log_probs[action]

    loss.backward()

    return logits.grad

if __name__ == "__main__":
    logits = torch.tensor([1.0, 2.0, 3.0])

    action = 1
    reward = 2.0

    manual_grad = manual_policy_gradient(
        logits, action, reward
    )

    autograd_grad = autograd_policy_gradient(
        logits, action, reward
    )

    print("Manual gradient:", manual_grad)
    print("Autograd gradient:", autograd_grad)

    print(
        "Is correct:",
        torch.allclose(manual_grad, autograd_grad, atol=1e-6)
    )