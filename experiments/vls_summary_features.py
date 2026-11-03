"""Fixed group summaries and Gaussian-preserving residual permutations."""
import numpy as np
import torch

CONDITIONED = [0, 6, 7, 8, 9]
AUXILIARY = [1, 2, 3, 4, 5]
ACTIVE = AUXILIARY + [10]
MODES = {
    'value_channel': ([10], 1),
    'value_grid2': ([10], 2),
    'value_grid4': ([10], 4),
    'aux_grid2': (AUXILIARY, 2),
    'aux_grid4': (AUXILIARY, 4),
    'joint_grid2': (ACTIVE, 2),
    'joint_grid4': (ACTIVE, 4),
}


def groups(x, frames, grid):
    assert x.shape == (1, 16, 11, 28, 28) and grid in (1, 2, 4)
    # Keep frame, channel and tile identity; only the last axis is permutable.
    side = 28 // grid
    v = x[:, :, frames]
    return v.reshape(1, 16, len(frames), grid, side, grid, side).permute(
        0, 1, 2, 3, 5, 4, 6).reshape(-1, side * side)


def summaries(x, grid):
    return groups(x, ACTIVE, grid).double().mean(-1)


def change(x, mode, seed):
    frames, grid = MODES[mode]
    before = groups(x, frames, grid)
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(before.shape), axis=-1)
    order = torch.as_tensor(order, device=x.device)
    after = before.gather(-1, order)
    side = 28 // grid
    values = after.reshape(1, 16, len(frames), grid, grid, side, side).permute(
        0, 1, 2, 3, 5, 4, 6).reshape(1, 16, len(frames), 28, 28)
    z = x.clone()
    z[:, :, frames] = values
    assert torch.equal(groups(z, frames, grid), after)
    assert torch.equal(before.sort(-1).values, after.sort(-1).values)
    drift = float((before.double().mean(-1) - after.double().mean(-1)).abs().max())
    assert drift < 1e-10
    assert torch.equal(z[:, :, CONDITIONED], x[:, :, CONDITIONED])
    untouched = [f for f in range(11) if f not in frames]
    assert torch.equal(z[:, :, untouched], x[:, :, untouched])
    fraction = float((before != after).float().mean())
    assert fraction > .8, ('Degenerate intervention', mode, fraction)
    return z, dict(max_summary_drift64=drift, changed_fraction=fraction,
                   preserved_groups=before.shape[0], group_size=before.shape[1])


def permutation_seed(index, candidate, member, block, replicate, mode):
    # Independent of outputs; fixed before any checkpoint results are observed.
    return int(np.random.SeedSequence([91327, index, candidate, member, block,
                                      replicate, list(MODES).index(mode)]).generate_state(1)[0])
