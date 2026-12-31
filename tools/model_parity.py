"""Compare Heme's layers and models with PyTorch and Transformers: outputs,
gradients of every parameter and input, and batch norm's running statistics.

    python tools/model_parity.py make     # random models and PyTorch's results
    heme-checks layers
"""

import pathlib
import shutil

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from transformers import BertConfig, BertForSequenceClassification, ViTConfig, ViTForImageClassification

out = pathlib.Path(__file__).resolve().parent.parent / "build" / "layers"


def randomise(module, spread=0.3):
    """Away from the default initialisation, so every term matters."""
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, spread)
    return module


def leaf(*shape):
    return torch.randn(*shape).requires_grad_()


def write(name, module, inputs, outputs, extra=None, weights=True, strip=""):
    """Backpropagates `sum(output * probe)` and stores everything Heme needs."""
    reference = dict(extra or {})
    total = 0
    for key, value in outputs.items():
        probe = torch.randn_like(value)
        reference["probe." + key] = probe
        reference["out." + key] = value.detach()
        total = total + (value * probe).sum()
    total.backward()
    for key, value in inputs.items():
        reference["in." + key] = value.detach().float()
        if value.requires_grad:
            reference["grad.in." + key] = value.grad
    if module is not None:
        for key, p in module.named_parameters():
            assert p.grad is not None, (name, key)
            reference["grad." + key.removeprefix(strip)] = p.grad
            if weights:
                reference["w." + key] = p.detach()
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in reference.items()}, folder / "reference.safetensors")


class Cnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(8)
        self.fc = nn.Linear(8 * 2 * 3, 5)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        return self.fc(x.flatten(1))


def cnn(train):
    model = randomise(Cnn()).train(train)
    with torch.no_grad():
        for bn in (model.bn1, model.bn2):
            bn.running_mean.normal_(0, 0.5)
            bn.running_var.uniform_(0.5, 1.5)
    before = {"buffer." + k: v.clone() for k, v in model.named_buffers() if "running" in k}
    x = leaf(6, 2, 8, 12)
    logits = model(x)
    after = {"after." + k: v.clone() for k, v in model.named_buffers() if "running" in k}
    write("cnn_train" if train else "cnn_eval", model, {"x": x}, {"logits": logits}, {**before, **after})


class Convs(nn.Module):
    def __init__(self):
        super().__init__()
        self.grouped = nn.Conv2d(4, 6, (3, 2), stride=(2, 1), padding=(1, 1), groups=2)
        self.line = nn.Conv1d(3, 4, 3, stride=2, padding=1)


def convs():
    model = randomise(Convs())
    image, signal = leaf(2, 4, 7, 6), leaf(2, 3, 9)
    two = model.grouped(image)
    one = model.line(signal)
    write("convs", model, {"image": image, "signal": signal}, {
        "conv2d": two,
        "conv1d": one,
        "max": F.max_pool2d(image, 3, 2, 1),
        "average": F.avg_pool2d(image, 3, 2, 1, count_include_pad=False),
        "padded": F.avg_pool2d(image, 3, 2, 1),
        "max1d": F.max_pool1d(signal, 3, 2, 1),
        "average1d": F.avg_pool1d(signal, 2, 2),
    })


def losses():
    x, y = leaf(4, 5), leaf(4, 5)
    probabilities = torch.rand(4, 5).requires_grad_()
    logits = (torch.randn(4, 5) * 20).requires_grad_()
    write("losses", None, {"x": x, "y": y, "logits": logits, "p": probabilities}, {
        "mse": F.mse_loss(x, y).reshape(1),
        "bce": F.binary_cross_entropy_with_logits(logits, probabilities).reshape(1),
        "huber": F.huber_loss(x * 3, y, delta=0.8).reshape(1),
    })


class Mlp(nn.Module):
    """Under the name `mlp.layers.N`, as Heme's `Mlp.new(.., "mlp", ..)` has it."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.layers = nn.ModuleList([nn.Linear(5, 9), nn.Linear(9, 7), nn.Linear(7, 3)])

    def forward(self, x):
        for layer in self.mlp.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.mlp.layers[-1](x)


class Named(nn.Module):
    """A recurrent layer under the name Heme gives it."""

    def __init__(self, kind):
        super().__init__()
        self.rnn = kind(5, 7, num_layers=2, batch_first=True)


def mlp():
    model = randomise(Mlp())
    x = leaf(4, 5)
    write("mlp", model, {"x": x}, {"y": model(x)})


def recurrent(name, kind):
    model = randomise(Named(kind), 0.5)
    x = leaf(3, 6, 5)
    output, state = model.rnn(x)
    outputs = {"output": output}
    if isinstance(state, tuple):
        outputs["hidden"], outputs["cell"] = state
    else:
        outputs["hidden"] = state
    write(name, model, {"x": x}, outputs)


class Encoder(nn.Module):
    def __init__(self, norm_first, activation):
        super().__init__()
        layer = nn.TransformerEncoderLayer(8, 2, 12, dropout=0.0, activation=activation,
                                           batch_first=True, norm_first=norm_first)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)


def encoder(name, norm_first, activation):
    model = randomise(Encoder(norm_first, activation))
    x = leaf(3, 5, 8)
    keep = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    y = model.encoder(x, src_key_padding_mask=keep == 0)
    write(name, model, {"x": x}, {"y": y}, {"keep": keep.float()})


def bert():
    model = BertForSequenceClassification(BertConfig(
        vocab_size=50, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48,
        max_position_embeddings=16, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        classifier_dropout=0.0, num_labels=3, attn_implementation="eager"))
    randomise(model, 0.2)
    shutil.rmtree(out / "bert", ignore_errors=True)
    model.save_pretrained(out / "bert")
    tokens = torch.randint(0, 50, (2, 9))
    types = torch.tensor([[0] * 5 + [1] * 4] * 2)
    keep = torch.tensor([[1] * 9, [1] * 6 + [0] * 3])
    result = model(tokens, attention_mask=keep, token_type_ids=types, output_hidden_states=True)
    write("bert", model, {}, {"logits": result.logits, "hidden": result.hidden_states[-1]},
          {"tokens": tokens.float(), "types": types.float(), "keep": keep.float()},
          weights=False, strip="bert.")


def vit():
    model = ViTForImageClassification(ViTConfig(
        image_size=12, patch_size=4, num_channels=3, hidden_size=24, num_hidden_layers=2,
        num_attention_heads=3, intermediate_size=40, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, num_labels=4, attn_implementation="eager"))
    randomise(model, 0.2)
    shutil.rmtree(out / "vit", ignore_errors=True)
    model.save_pretrained(out / "vit")
    images = leaf(2, 3, 12, 12)
    result = model(images, output_hidden_states=True)
    hidden = model.vit(images).last_hidden_state
    # Gradients are named as the saved checkpoint names them, not as this
    # Transformers release names its modules.
    renames = [("layers.", "encoder.layer."), ("attention.q_proj", "attention.attention.query"),
               ("attention.k_proj", "attention.attention.key"), ("attention.v_proj", "attention.attention.value"),
               ("attention.o_proj", "attention.output.dense"), ("mlp.fc1", "intermediate.dense"),
               ("mlp.fc2", "output.dense")]

    class Saved:
        def named_parameters(self):
            for key, p in model.named_parameters():
                for old, new in renames:
                    key = key.replace(old, new)
                yield key, p

    write("vit", Saved(), {"images": images}, {"logits": result.logits, "hidden": hidden},
          weights=False, strip="vit.")


if __name__ == "__main__":
    torch.manual_seed(0)
    cnn(True)
    cnn(False)
    convs()
    losses()
    mlp()
    recurrent("rnn", nn.RNN)
    recurrent("gru", nn.GRU)
    recurrent("lstm", nn.LSTM)
    encoder("encoder_post", False, "relu")
    encoder("encoder_pre", True, "gelu")
    bert()
    vit()
    print("wrote", out)
