"""Reference values for the losses in heme/rl/selfplay and heme/rl/llm.

    python heme/rl/llm/reference.py

The numbers it prints are the ones the tests next to it expect.
"""
import torch
import torch.nn.functional as F


def show(name, *values):
    print(name, *[[round(x, 6) for x in v.detach().flatten().tolist()] for v in values])


def leaf(values):
    return torch.tensor(values, dtype=torch.float32, requires_grad=True)


# AlphaZero: masked cross entropy to the search policy plus value error.
logits = leaf([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])
values = leaf([[0.2], [-0.4]])
targets = torch.tensor([[0.75, 0.25, 0.0], [0.1, 0.6, 0.3]])
legal = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
outcomes = torch.tensor([[1.0], [-1.0]])
masked = logits.masked_fill(legal == 0, -1e9)
loss = -(targets * F.log_softmax(masked, -1)).sum() / 2 + ((values - outcomes) ** 2).mean()
loss.backward()
show("alphazero", loss, logits.grad, values.grad)

# DPO.
chosen, rejected = leaf([[-2.0], [-5.0]]), leaf([[-3.0], [-1.0]])
ref_chosen, ref_rejected = torch.tensor([[-2.5], [-4.0]]), torch.tensor([[-2.0], [-2.0]])
loss = -F.logsigmoid(0.5 * ((chosen - rejected) - (ref_chosen - ref_rejected))).mean()
loss.backward()
show("dpo", loss, chosen.grad, rejected.grad)

# Reward model (Bradley-Terry).
better, worse = leaf([[1.5], [-0.5]]), leaf([[0.0], [2.0]])
loss = -F.logsigmoid(better - worse).mean()
loss.backward()
show("preference", loss, better.grad, worse.grad)

# GRPO group advantages, as TRL's GRPOTrainer computes them.
rewards = torch.tensor([[1.0, 0.0, 0.5, 0.0], [2.0, 2.0, 2.0, 2.0]])
adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
show("advantages", adv)

# GRPO loss, as TRL's GRPOTrainer computes it.
new = leaf([[-1.0, -2.0, -0.5], [-0.2, -1.5, -3.0]])
old = torch.tensor([[-1.5, -1.5, -0.5], [-0.2, -2.5, -0.1]])
ref = torch.tensor([[-1.2, -1.0, -0.9], [-0.4, -1.5, -0.2]])
mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
advantage = torch.tensor([1.2, -0.8])
ratio = torch.exp((new - old) * mask)
surrogate = torch.min(ratio * advantage[:, None], torch.clamp(ratio, 0.8, 1.2) * advantage[:, None])
d = (ref - new) * mask
per_token = -(surrogate - 0.1 * (torch.exp(d) - d - 1))
loss = ((per_token * mask).sum(1) / mask.sum(1)).mean()
loss.backward()
show("grpo", loss, new.grad)

# Elo.
expected = 1 / (1 + 10 ** ((1600 - 1500) / 400))
print("elo", expected, 1500 + 32 * (1 - expected), 1600 - 32 * (1 - expected))
