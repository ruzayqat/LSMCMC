"""
loc_smcmc_swe_exact_from_Gauss.py
=================================
Helper functions that the filters in ``mlswe/`` import at module level
(``partition_domain``, ``get_divisors``, ``gaussian_block_means``).  The
original file of this name was not included in the public repository;
this replacement provides the same interface.

partition_domain(Ngy, Ngx, N) -> (block_list, labels, nblocks, nby, nbx, bh, bw)
    Rectangular partition of an Ngy x Ngx grid into about N blocks of
    bh x bw cells, as square as possible.  ``block_list`` is a list of
    ((y0, y1), (x0, x1)) index ranges, ``labels`` an (Ngy, Ngx) integer
    array with the block id of every cell.  If N does not tile the grid
    exactly, the closest achievable block count is used.
"""
import numpy as np


def get_divisors(n):
    n = int(n)
    return [d for d in range(1, n + 1) if n % d == 0]


def partition_domain(Ngy, Ngx, N=None, **kwargs):
    if N is None:
        N = kwargs.get('num_subdomains', kwargs.get('Gamma', 1))
    N = max(1, int(N))
    best = None
    for nby in get_divisors(Ngy):
        for nbx in get_divisors(Ngx):
            bh, bw = Ngy // nby, Ngx // nbx
            score = (abs(nby * nbx - N), abs(bh - bw), -min(bh, bw))
            if best is None or score < best[0]:
                best = (score, nby, nbx, bh, bw)
    _, nby, nbx, bh, bw = best
    block_list = []
    labels = np.zeros((Ngy, Ngx), dtype=int)
    b = 0
    for iy in range(nby):
        for ix in range(nbx):
            y0, y1 = iy * bh, (iy + 1) * bh
            x0, x1 = ix * bw, (ix + 1) * bw
            block_list.append(((y0, y1), (x0, x1)))
            labels[y0:y1, x0:x1] = b
            b += 1
    nblocks = len(block_list)
    if nblocks != N:
        print(f"[partition_domain] requested {N} blocks, using {nblocks} "
              f"({nby}x{nbx} blocks of {bh}x{bw} cells)")
    return block_list, labels, nblocks, nby, nbx, bh, bw


def gaussian_block_means(samples, M):
    """Average n i.i.d. sample columns into M random groups -> (d, M)."""
    d, n = samples.shape
    perm = np.random.permutation(n)
    base, rem = divmod(n, M)
    means = np.zeros((d, M))
    groups = []
    start = 0
    for i in range(M):
        size = base + (1 if i < rem else 0)
        idx = perm[start:start + size]
        groups.append(idx)
        means[:, i] = samples[:, idx].mean(axis=1)
        start += size
    return means, groups
