import math
import torch
from torch import nn
import torch.nn.functional as F


class PCDGE(nn.Module):
    INIT_STREAM_OFFSET = 37

    def __init__(self, classes):
        super(PCDGE, self).__init__()

        self.genetic = nn.Sequential(
            nn.Linear(90, 40), nn.SiLU(), nn.Dropout(0.18),
            nn.Linear(40, 16), nn.SiLU()
        )
        self.skip = nn.Linear(90, 1, bias=False)
        nn.init.zeros_(self.skip.weight)
        self.node = nn.Linear(4, 12)
        self.context = nn.Linear(16, 12)
        self.order = nn.Parameter(torch.randn(4, 12)[:classes] * 0.08)

        torch.rand(self.INIT_STREAM_OFFSET)
        self.endpoints = nn.Linear(12, 2)
        self.edge_scale = nn.Parameter(torch.tensor([1.0, 0.4, 0.6]))
        self.value = nn.Linear(12, 2)
        self.message = nn.Linear(5, 12)

        self.qkv = nn.Linear(12, 36)
        self.norm = nn.LayerNorm(12)
        bias = torch.zeros(classes, classes)
        if classes == 4:
            bias[1, 3] = bias[3, 1] = -1
        self.register_buffer('bias', bias)

    def forward(self, genetic, node, corr, index, prior, anchors):
        g = self.genetic(genetic)
        h = self.node(torch.cat([node, node], dim=-1))
        h = h + self.context(g)[:, None, :] + self.order
        h, first, attention = self.aggregate(h, corr, index, prior, anchors)
        h = self.cross_attention(h)
        return h, g, first, attention

    def aggregate(self, h, corr, index, prior, anchors):
        target, neighbour = self.endpoints(h).unbind(-1)
        pair = target[:, :, None] + neighbour[index].transpose(1, 2)
        score = prior.clamp_min(1e-8).log()[:, None, :] + F.leaky_relu(pair, 0.2)

        a, b, c = self.edge_scale
        diff = (corr - corr.mean(1, keepdim=True)).abs()
        score = score + a * corr.abs() + b * corr + c * diff
        valid = (prior > 0)[:, None, :]
        attention = score.masked_fill(~valid, -1e4).softmax(-1) * valid

        neighbours = self.value(h)[index].transpose(1, 2)
        message = (attention.unsqueeze(-1) * neighbours).sum(2)
        first = (attention * anchors[index][:, None, :]).sum(2)
        mean_corr = (attention * corr).sum(2)
        mean_abs = (attention * corr.abs()).sum(2)
        info = torch.stack([mean_corr, mean_abs, 5 * first], dim=-1)
        h = h + self.message(torch.cat([message, info], dim=-1))
        return h, first, attention

    def cross_attention(self, h):
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        attention = (score + self.bias).softmax(-1)
        return self.norm(h + torch.matmul(attention, v))
