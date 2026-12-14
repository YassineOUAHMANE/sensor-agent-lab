"""Linear-probe ablation: random vs masked-AE encoder, mean vs mean+std pooling.

    python scripts/ssl_ablation.py runs/lab.duckdb
"""
import sys
import time

import duckdb
import torch

from sensor_agent_lab import tools
from sensor_agent_lab.models import MaskedAutoencoder
from sensor_agent_lab.train import Scaler, _batches, linear_probe


def embed(m, x, pool):
    with torch.no_grad():
        out = []
        for i in range(0, len(x), 1024):
            h = m.encoder(m.proj(m.patchify(torch.from_numpy(x[i:i + 1024]))) + m.pos)
            out.append(torch.cat([h.mean(1), h.std(1)], 1) if pool == "mean+std" else h.mean(1))
        return torch.cat(out).numpy()


def pretrain(x, mask, epochs, patch):
    torch.manual_seed(0)
    m = MaskedAutoencoder(x.shape[-1], patch=patch)
    gen = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xt = torch.from_numpy(x)
    m.train()
    for _ in range(epochs):
        for b in _batches(len(xt), 256, True, gen):
            opt.zero_grad()
            m(xt[b], mask_ratio=mask).backward()
            opt.step()
    return m


def main(db):
    con = duckdb.connect(db, read_only=True)
    tr, te = tools.query_windows(con, "train"), tools.query_windows(con, "test")
    sc = Scaler(tr["x"])
    xtr, xte = sc(tr["x"]), sc(te["x"])
    probe = lambda m, pool: linear_probe(embed(m, xtr, pool), tr["activity"],
                                         embed(m, xte, pool), te["activity"])
    torch.manual_seed(0)
    rand = MaskedAutoencoder(9)
    print("| encoder | pooling | probe accuracy |\n|---|---|---|")
    for pool in ("mean", "mean+std"):
        print(f"| random init | {pool} | {probe(rand, pool):.3f} |")
    for mask, epochs, patch in [(0.4, 8, 8), (0.6, 20, 8), (0.6, 20, 16)]:
        t0 = time.perf_counter()
        m = pretrain(xtr, mask, epochs, patch)
        for pool in ("mean", "mean+std"):
            print(f"| masked AE (mask {mask}, {epochs} ep, patch {patch}) | {pool} | {probe(m, pool):.3f} |",
                  flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
