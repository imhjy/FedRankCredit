"""FedRankCredit candidate generation and two-fold ranking credit."""
from itertools import combinations

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


def candidates(previous, local, observed, progress, search):
    step = 1 - 0.999 * progress
    present = observed.any(0)
    has_age = bool(present.any())

    def average(prefer=()):
        w = [1.5 if i in prefer else 1.0 for i in range(len(local))]
        group = observed * observed.new_tensor(w, dtype=torch.float32)[:, None]
        group = group / group.sum(0).clamp_min(1)
        common = [a / sum(w) for a in w]
        result = {}
        for key, old in previous.items():
            if key.endswith(".S"):
                value = sum(m[key] * g[:, None] for m, g in zip(local, group))
                value[~present] = old[~present].float()
                if has_age:
                    half = value.size(1) // 2
                    value[:, :half] = value[present, :half].mean(0)
            else:
                value = sum(m[key] * a for m, a in zip(local, common))
            result[key] = step * value + (1 - step) * old
        return result

    base = average()
    if not search:
        return [base]
    clients = range(len(local))
    choices = [base] + [average((i,)) for i in clients]
    if len(local) > 2:
        choices.extend(average(pair) for pair in combinations(clients, 2))
    for scale in (0.5, min(1.5, 1 / step)):
        choices.append({k: torch.lerp(v, base[k], scale) for k, v in previous.items()})
    return choices


def panel(indices, labels, sources, score, features):
    """Six fixed strata from the warm-up margin and visual similarity."""
    pos, neg = indices[labels[indices] == 1], indices[labels[indices] == 0]
    i, j = (sources[pos, None] == sources[neg]).nonzero(as_tuple=True)
    if not len(i):
        raise ValueError("Each probe fold needs a source with both classes")
    p, n = pos[i], neg[j]
    margin = score[p] - score[n]
    sim = (features[p] * features[n]).sum(1)
    group = 2 * torch.bucketize(margin, torch.tensor([-0.25, 0.25])) + (sim >= sim.median())
    membership = F.one_hot(group, 6).float()
    count = membership.sum(0)
    support = [min(p[mask].unique().numel(), n[mask].unique().numel()) for mask in membership.T.bool()]
    return p, n, membership / count.clamp_min(1), count / len(p), torch.tensor(support).float()


def disparity(score, y, attr):
    prob = score.sigmoid()
    rates = []
    for g in attr[attr >= 0].unique():
        mask = attr == g
        neg, pos = mask & (y == 0), mask & (y == 1)
        if min(neg.sum(), pos.sum()) >= 4:
            rates.append(torch.stack([prob[:, m].mean(1) for m in (mask, neg, pos)]))
    if len(rates) >= 2:
        rates = torch.stack(rates)
        spread = rates.amax(0) - rates.amin(0)
        gap = (spread[0] + spread[1:].amax(0)) / 2
        return (gap - gap[0]).clamp_min(0)


@torch.no_grad()
def predict(model, batches):
    outputs = [model(x, age) for x, _, age, _ in batches]
    logits, features = [torch.cat(t).float().cpu() for t in zip(*outputs)]
    return logits[:, 1] - logits[:, 0], features


class RankCredit:
    def __init__(self, model, probes):
        self.clients = []
        for data in probes:
            batches = list(DataLoader(data, 64))
            y, age, sex = [torch.cat(t) for t in list(zip(*batches))[1:]]
            score, features = predict(model, batches)
            features = F.normalize(features, dim=1)
            folds = [panel(idx, y, data.sources, score, features)
                     for idx in torch.arange(len(y)).chunk(2)]
            self.clients.append((batches, y, age, sex, folds))
        panels = [fold for *_, folds in self.clients for fold in folds]
        self.mass = torch.stack([p[3] for p in panels])
        self.support = torch.stack([p[4] for p in panels])
        self.covered = torch.zeros_like(self.mass)

    @torch.no_grad()
    def choose(self, model, choices):
        predictions = []
        for weights in choices:
            model.restore(weights)
            predictions.append([predict(model, batches)[0] for batches, *_ in self.clients])

        risks, errors, gaps = [], [], []
        for scores, (_, y, age, sex, folds) in zip(zip(*predictions), self.clients):
            score = torch.stack(scores)
            for p, n, assignment, *_ in folds:
                margin = score[:, p] - score[:, n]
                risks.append(F.softplus(-margin) @ assignment)
                prob = (-margin / 0.35).sigmoid()
                errors.append(((prob - prob[0]).clamp_min(0) * (margin[0] > 0)).mean(1))
            for attr in (age, sex):
                gap = disparity(score, y, attr)
                if gap is not None:
                    gaps.append(gap)

        # Dimensions are candidate, client-fold, stratum.
        risk = torch.stack(risks, dim=1)
        gain = risk[0] - risk
        site = (gain * self.mass).sum(-1)
        reliability = self.support / (self.support + 12)
        credit = reliability * gain + (1 - reliability) * site[..., None]
        priority = torch.tensor([0.85, 0.85, 2., 2., 0.35, 0.35])
        weight = (self.mass * priority).sqrt() / (1 + self.covered)
        weight /= weight.sum(-1, keepdim=True)
        harm = ((-credit).clamp_min(0) * (self.support >= 8)).amax(-1).mean(1)
        utility = 0.65 * site.mean(1) + 0.35 * (credit * weight).sum(-1).mean(1) - 0.1 * harm
        utility -= 0.5 * torch.stack(errors).mean(0) + 0.5 * (-site).clamp_min(0).mean(1)
        if gaps:
            utility -= 0.25 * torch.stack(gaps).mean(0)
        if not torch.isfinite(utility).all():
            raise ValueError("Non-finite candidate scores")
        feasible = (site.reshape(len(choices), -1, 2).mean(1) >= 0).all(1)
        best = int(utility.masked_fill(~feasible, -torch.inf).argmax())
        improved = (gain[best] > 0) & (self.support >= 8)
        self.covered = 0.85 * self.covered + 0.15 * improved.float()
        return best
