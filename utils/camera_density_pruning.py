"""Global camera-distance pruning and persistent identities of deleted cells."""
import math
import torch


@torch.no_grad()
def camera_union_keep_mask(density, centers, camera_centers, scene_scale, peak, radius):
    """Delete if ANY camera has f(distance) > sigma*S, with no visibility filter.

    f decreases with distance, so the loop over cameras is exactly equivalent
    to testing the nearest training camera. Equality retains the cell.
    """
    if (not math.isfinite(peak) or peak < 0 or not math.isfinite(radius) or radius <= 0
            or not math.isfinite(float(scene_scale)) or scene_scale <= 0):
        raise ValueError('Invalid camera-density pruning settings')
    sigma = density.detach().reshape(-1)
    if centers.shape != (len(sigma), 3) or camera_centers.ndim != 2 or camera_centers.shape[1] != 3 or len(camera_centers) == 0:
        raise ValueError('Invalid cell/camera positions')
    if not all(torch.isfinite(x).all() for x in (sigma, centers, camera_centers)):
        raise ValueError('Non-finite density or camera geometry')
    if peak == 0:
        return torch.ones_like(sigma, dtype=torch.bool)
    keep = torch.empty_like(sigma, dtype=torch.bool)
    # Bounded working memory; avoid cdist's squared-norm cancellation near cameras.
    for start in range(0, len(sigma), 32768):
        x = centers[start:start+32768].detach()
        nearest_sq = torch.full((len(x),), float('inf'), device=x.device, dtype=x.dtype)
        for first in range(0, len(camera_centers), 32):
            d2 = (x[:, None] - camera_centers[None, first:first+32]).square().sum(-1)
            nearest_sq = torch.minimum(nearest_sq, d2.min(dim=1).values)
        threshold = peak / (1 + nearest_sq / (radius * scene_scale)**2)
        keep[start:start+len(x)] = sigma[start:start+len(x)] * scene_scale >= threshold
    if not keep.any():
        raise ValueError('Camera-density threshold would delete every tetrahedron')
    return keep


def _cell_hash(cells):
    # Hashes accelerate lookup only; full vertex identities are always checked.
    x = cells.to(torch.int64)
    return ((x[:, 0] * 6364136223846793005) ^ (x[:, 1] * 1442695040888963407)
            ^ (x[:, 2] * 3202034522624059733) ^ (x[:, 3] * 3935559000370003845))


class DeletedCells:
    """Global cell deletion, preserved across Delaunay rebuilds and checkpoints.

    Vertex order is irrelevant. Hash collisions are resolved by exact comparison.
    Vertex compaction/insertion must remap identities before rebuilding topology.
    """
    def __init__(self, cells):
        self.cells = cells.detach().sort(dim=1).values
        self._index()

    def _index(self):
        keys = _cell_hash(self.cells)
        self.keys, order = keys.sort()
        self.cells = self.cells[order]

    @torch.no_grad()
    def keep(self, indices):
        if not len(self.cells):
            return torch.ones(len(indices), dtype=torch.bool, device=indices.device)
        result = torch.ones(len(indices), dtype=torch.bool, device=indices.device)
        for start in range(0, len(indices), 262144):
            rows = indices[start:start+262144].sort(dim=1).values
            keys = _cell_hash(rows)
            lo = torch.searchsorted(self.keys, keys)
            hi = torch.searchsorted(self.keys, keys, right=True)
            hit = lo < hi
            deleted = torch.zeros_like(hit)
            deleted[hit] = (self.cells[lo[hit]] == rows[hit]).all(dim=1)
            collisions = (hi-lo > 1)
            for key in keys[collisions].unique().tolist():
                which = (keys == key).nonzero().flatten()
                a, b = int(lo[which[0]]), int(hi[which[0]])
                for first in range(0, len(which), 256):
                    subset = which[first:first+256]
                    deleted[subset] = (rows[subset, None] == self.cells[None, a:b]).all(-1).any(-1)
            result[start:start+len(rows)] = ~deleted
        return result

    @torch.no_grad()
    def add(self, cells):
        cells = cells[self.keep(cells)].sort(dim=1).values
        if len(cells):
            self.cells = torch.cat([self.cells, cells])
            self._index()

    @torch.no_grad()
    def remap(self, old_to_new):
        cells = old_to_new[self.cells.long()]
        self.cells = cells[(cells >= 0).all(dim=1)].sort(dim=1).values
        self._index()


@torch.no_grad()
def prune_from_cameras(model, camera_centers, peak, radius):
    density = model.calc_tet_density()
    centers = model.vertices[model.indices].mean(dim=1)
    keep = camera_union_keep_mask(density, centers, camera_centers,
                                 float(model.scene_scaling), peak, radius)
    removed = model.indices[~keep]
    ledger = getattr(model, 'deleted_cells', None)
    if ledger is None:
        ledger = DeletedCells(model.indices[:0])
        model.deleted_cells = ledger
    ledger.add(removed)
    model.empty_indices = torch.cat([model.empty_indices, removed])
    model.indices = model.indices[keep]
    model.compute_adjacency()
    return dict(kept=int(keep.sum()), removed=int((~keep).sum()),
                deleted_cell_identities=len(ledger.cells), cameras=len(camera_centers),
                peak=peak, radius=radius, global_deletion=True)
