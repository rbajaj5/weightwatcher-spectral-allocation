"""Small causal character model. No dropout or stochastic layers."""
from pathlib import Path
import hashlib
import urllib.request

import torch
from torch import nn
from torch.nn import functional as F

SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CONTEXT, BATCH, WIDTH, HEADS, DEPTH = 64, 16, 64, 4, 2


def corpus():
    path = Path("data/input.txt")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        payload = urllib.request.urlopen(URL, timeout=60).read()
        if hashlib.sha256(payload).hexdigest() != SHA:
            raise ValueError("unexpected corpus download")
        path.write_bytes(payload)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("wrong input file")
    table = {b: i for i, b in enumerate(sorted(set(raw)))}
    ids = torch.tensor([table[b] for b in raw])
    i, j = 8 * len(ids) // 10, 9 * len(ids) // 10
    return len(table), ids[:i], ids[i:j], ids[j:]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.a, self.b = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4*d, bias=False)
        self.down = nn.Linear(4*d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        z = self.qkv(self.a(x)).view(b, t, 3, HEADS, d // HEADS)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.b(x))))


class LM(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, WIDTH)
        self.pos = nn.Parameter(torch.randn(CONTEXT, WIDTH) * 0.02)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, vocab, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)

    def hidden(self):
        return nn.ModuleDict({f"b{i}_{name}": getattr(layer, name)
                              for i, layer in enumerate(self.blocks)
                              for name in ("qkv", "out", "up", "down")})

    def forward(self, tok):
        x = self.embed(tok) + self.pos[:tok.size(1)]
        return self.head(self.norm(self.blocks(x)))


def batch(stream, starts):
    ids = starts[:, None] + torch.arange(CONTEXT + 1)
    data = stream[ids]
    return data[:, :-1], data[:, 1:]


@torch.no_grad()
def evaluate(model, stream):
    """Nonoverlapping blocks of targets. The last short block is omitted."""
    starts = torch.arange(0, len(stream) - CONTEXT, CONTEXT)
    loss, correct = 0.0, 0
    for idx in starts.split(64):
        x, y = batch(stream, idx)
        out = model(x)
        loss += F.cross_entropy(out.flatten(0, 1), y.flatten(), reduction="sum").item()
        correct += (out.argmax(-1) == y).sum().item()
    n = len(starts) * CONTEXT
    return loss / n, correct / n
