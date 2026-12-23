import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PCDGE(nn.Module):
    INIT_STREAM_OFFSET = 37

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.genetic = nn.Sequential(nn.Linear(90, 40), nn.SiLU(), nn.Dropout(0.18), nn.Linear(40, 16), nn.SiLU())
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
        self.register_buffer("bias", bias)

    def aggregate(
        self, h: Tensor, corr: Tensor, index: Tensor, prior: Tensor, anchors: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        valid = (prior > 0)[:, None, :]
        u, v = self.endpoints(h).unbind(-1)
        affinity = F.leaky_relu(u[:, :, None] + v[index].transpose(1, 2), 0.2)
        a, b, c = self.edge_scale
        logits = prior.clamp_min(1e-8).log()[:, None, :] + affinity
        logits = logits + a * corr.abs() + b * corr + c * (corr - corr.mean(1, keepdim=True)).abs()
        attention = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
        msg = (attention[..., None] * self.value(h)[index].transpose(1, 2)).sum(2)
        first = (attention * anchors[index][:, None, :]).sum(2)
        stats = torch.stack([(attention * corr).sum(2), (attention * corr.abs()).sum(2), first * 5], -1)
        return h + self.message(torch.cat([msg, stats], -1)), first, attention

    def forward(
        self,
        genetic: Tensor,
        node: Tensor,
        corr: Tensor,
        index: Tensor,
        prior: Tensor,
        anchors: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        g = self.genetic(genetic)
        h = self.node(torch.cat([node, node], -1)) + self.context(g)[:, None, :] + self.order
        h, first, attention = self.aggregate(h, corr, index, prior, anchors)
        q, k, v = self.qkv(h).chunk(3, -1)
        across = (q @ k.transpose(-2, -1) / 12**0.5 + self.bias).softmax(-1)
        return self.norm(h + across @ v), g, first, attention
