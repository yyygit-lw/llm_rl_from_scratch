import torch

logits = torch.tensor(
    [1.0,1.0,1.0],requires_grad=True
)

print("Logits: ", logits)

probs = torch.softmax(logits,dim = -1)
print("Probabilities:", probs)

action = 1
reward = -1

log_probs = torch.log_softmax(logits,dim = -1)
selected_log_prob = log_probs[action]

print("Log probabilities:", log_probs)
print("Selected log probability:", selected_log_prob)

loss = -reward * selected_log_prob
print("Loss:", loss)

loss.backward()
print("Gradient:",logits.grad)

learning_rate = 0.1

with torch.no_grad():
    logits -= learning_rate * logits.grad
print("Updated Logits:", logits)

new_probs = torch.softmax(logits,dim = -1)
print("New Probabilities:", new_probs)