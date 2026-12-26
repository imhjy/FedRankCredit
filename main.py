import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.nn import functional as F

from fedrankcredit.credit import RankCredit, candidates
from fedrankcredit.data import age_group, clients, read_image
from fedrankcredit.model import FedRankCredit


def fit(model, loader, lr):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    for image, y, age, _ in loader:
        image, y = image.to(model.ctx.device), y.to(model.ctx.device)
        flip = torch.rand(len(y), 1, 1, 1, device=image.device) < 0.5
        logits, _ = model(torch.where(flip, image.flip(-1), image), age)
        loss = F.cross_entropy(logits, y)
        score = logits[:, 1].float() - logits[:, 0].float()
        pos, neg = score[y == 1], score[y == 0]
        if len(pos) and len(neg):
            ranking = F.softplus(neg[None, :] - pos[:, None]).mean()
            loss = torch.lerp(loss.float(), ranking, 0.2)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite local loss")
        optimizer.zero_grad()
        loss.backward()
        # The original trainer registers the same SGD optimizer for both modules.
        optimizer.step()
        optimizer.step()
    return model.snapshot()


@torch.no_grad()
def validate(model, loaders):
    model.eval()
    aucs, labels, scores, weights = [], [], [], []
    for loader in loaders:
        predictions = [model(x, age)[0].float().softmax(1)[:, 1].cpu() for x, _, age, _ in loader]
        p = torch.cat(predictions).numpy()
        y = np.array([int(row["label"]) for row in loader.dataset.rows])
        if len(np.unique(y)) < 2:
            raise ValueError("Each validation client needs both classes")
        aucs.append(100 * roc_auc_score(y, p))
        labels.extend(y)
        scores.extend(p)
        weights.extend(1 / np.bincount(y)[y])

    # Maximize client-macro balanced accuracy, breaking ties toward 0.5.
    fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights, drop_intermediate=False)
    gain = tpr - fpr
    tied = thresholds[(gain >= gain.max() - 1e-12) & (thresholds <= 1)]
    threshold = float(min(tied, key=lambda t: abs(t - 0.5)))
    print(f"Macro AUROC {np.mean(aucs):.3f}%  Worst {min(aucs):.3f}%  Threshold {threshold:.6f}")
    return float(np.mean(aucs)), threshold


def rosters(observed):
    yield list(range(len(observed)))
    pools = [[i for i, row in enumerate(observed) if bool(row.any()) == known] for known in (True, False)]
    while True:
        for pool in pools:
            np.random.shuffle(pool)
        for start in range(0, max(map(len, pools)), 2):
            yield sorted(i for pool in pools for i in pool[start:start + 2])


def train(model, root, rounds, checkpoint):
    loaders, probes, val = clients(root)
    observed = torch.stack([d.dataset.observed for d in loaders]).to(model.ctx.device)
    weights, server, best = model.snapshot(), None, -1
    for epoch, active in zip(range(rounds), rosters(observed.cpu())):
        local = []
        for i in active:
            model.restore(weights)
            local.append(fit(model, loaders[i], 0.001 if epoch < 40 else 0.0001))
        model.eval()
        choices = candidates(weights, local, observed[active], epoch / rounds, server is not None)
        chosen = server.choose(model, choices) if server else 0
        weights = choices[chosen]
        model.restore(weights)
        step = epoch + 1
        print(f"Round {step}/{rounds}  Candidate {chosen + 1}/{len(choices)}", flush=True)
        if step == 5 and step < rounds:
            server = RankCredit(model, probes)
        if step in (1, rounds) or step % 5 == 0:
            auc, threshold = validate(model, val)
            if auc > best:
                best = auc
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"weights": model.snapshot(), "threshold": threshold, "round": step}, checkpoint)


def main():
    parser = argparse.ArgumentParser(description="FedRankCredit on FedGlaucoBench")
    parser.add_argument("action", choices=["train", "val", "infer"])
    parser.add_argument("path", type=Path, help="FedGlaucoBench root or one image for infer")
    parser.add_argument("--checkpoint", type=Path, default=Path("best.pt"))
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--age", type=float, help="Age in years for infer")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    model = FedRankCredit("cuda" if torch.cuda.is_available() else "cpu")
    if args.action == "train":
        return train(model, args.path, args.rounds, args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.restore(saved["weights"])
    if args.action == "val":
        return validate(model, clients(args.path)[2])
    with torch.no_grad():
        image = read_image(args.path).unsqueeze(0)
        logits, _ = model.eval()(image, torch.tensor([age_group(args.age)]))
        p = logits.float().softmax(1)[0, 1].item()
        print(f"probability={p:.6f}  label={int(p >= saved['threshold'])}")


if __name__ == "__main__":
    main()
