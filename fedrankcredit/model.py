import clip
import torch
from torch import nn
from torch.nn import functional as F


class FairLoRA(nn.Module):
    def __init__(self, linear, rank=12, alpha=2.0):
        super().__init__()
        self.linear = linear
        self.scale = alpha / rank
        weight = linear.weight
        self.A = nn.Parameter(weight.new_zeros(linear.in_features, rank))
        self.B = nn.Parameter(weight.new_empty(rank, linear.out_features).normal_())
        shared = torch.linspace(0.5, 0.1, rank // 2).to(weight)
        private = torch.stack([shared, shared.roll(-rank // 4)])
        self.S = nn.Parameter(torch.cat([shared.repeat(2, 1), 0.2 * private], dim=1))

    def forward(self, x, age):
        mix = F.one_hot(age.clamp_min(0), 2).to(x.dtype)
        mix = 0.7 * mix + 0.3 * (1 - mix)
        # Missing ages use the mean without updating the age-specific scales.
        s = torch.where(age[:, None] >= 0, mix @ self.S, self.S.detach().mean(0))
        return self.linear(x) + (((x @ self.A) * s) @ self.B) * self.scale


class FedRankCredit(nn.Module):
    def __init__(self, device):
        super().__init__()
        model, _ = clip.load("ViT-B/16", device=device)
        self.clip = model.requires_grad_(False)
        for block in model.visual.transformer.resblocks:
            block.mlp.c_fc = FairLoRA(block.mlp.c_fc)
            block.mlp.c_proj = FairLoRA(block.mlp.c_proj)
        ids = clip.tokenize(["X X X X not glaucoma.", "X X X X glaucoma."]).repeat(2, 1).to(device)
        self.register_buffer("tokens", model.token_embedding(ids).to(model.dtype))
        self.register_buffer("end", ids.argmax(1))
        self.ctx = nn.Parameter(self.tokens.new_empty(2, 4, 512).normal_(std=0.02))
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None])
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None])

    def encode_text(self):
        m = self.clip
        ctx = self.ctx.repeat_interleave(2, dim=0)
        x = torch.cat([self.tokens[:, :1], ctx, self.tokens[:, 5:]], dim=1)
        x = m.transformer((x + m.positional_embedding.to(m.dtype)).transpose(0, 1))
        x = m.ln_final(x.transpose(0, 1))
        return (x[torch.arange(4, device=x.device), self.end] @ m.text_projection).view(2, 2, -1)

    def forward(self, image, age):
        v = self.clip.visual
        image = (image.to(self.mean.device) / 255 - self.mean) / self.std
        age = age.to(image.device)
        x = v.conv1(image.to(self.clip.dtype)).flatten(2).transpose(1, 2)
        x = torch.cat([v.class_embedding.to(x).expand(len(x), 1, -1), x], dim=1)
        x = v.ln_pre(x + v.positional_embedding.to(x)).transpose(0, 1)
        for block in v.transformer.resblocks:
            x = x + block.attention(block.ln_1(x))
            mlp = block.mlp
            x = x + mlp.c_proj(mlp.gelu(mlp.c_fc(block.ln_2(x), age)), age)
        features = v.ln_post(x.transpose(0, 1)) @ v.proj
        pooled = features[:, 0]
        patches = F.normalize(features[:, 1:].transpose(0, 1), dim=2)
        text = self.encode_text()
        local = torch.einsum("mbd,ncd->mnbc", patches, F.normalize(text, dim=2)).contiguous()
        global_sim = F.normalize(pooled, dim=1) @ F.normalize(text.mean(0), dim=1).T
        return self.clip.logit_scale.exp() * torch.lerp(local.mean((0, 1)), global_sim, 0.35), pooled

    def snapshot(self):
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self, weights):
        for name, p in self.named_parameters():
            if p.requires_grad:
                p.copy_(weights[name])
