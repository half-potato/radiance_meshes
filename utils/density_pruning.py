"""Density culling decisions, independent of renderer and topology mutation."""
import math
import torch


def camera_density_gate(density, centers, camera_center, scene_scale, peak, radius):
    """Per-view hard gate: sigma*S >= peak / (1 + (distance/(radius*S))**2).

    S is the scene length; peak and radius are dimensionless. Distance is to
    the tetrahedron centroid, not its possibly exterior circumcenter. The
    decision has no gradient; retained density keeps its ordinary gradient.
    This does not mutate cells or parameters, so another camera can retain them.
    """
    if not math.isfinite(peak) or peak < 0 or not math.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid per-view density threshold or radius')
    if peak == 0:
        return density
    with torch.no_grad():
        distance = (centers.detach() - camera_center.detach().reshape(1, 3)).norm(dim=-1)
        threshold = peak / (1 + (distance / (radius * scene_scale)).square())
        keep = density.detach().reshape(-1) * scene_scale >= threshold
        # Preserve a failed field as a failure rather than hiding NaNs by culling.
        keep |= ~torch.isfinite(density.detach().reshape(-1))
    return torch.where(keep.reshape_as(density), density, torch.zeros_like(density))


def scheduled_density_threshold(iteration, threshold, start, ramp):
    """Threshold is dimensionless sigma * scene_scaling, not per-cell alpha."""
    if not math.isfinite(threshold) or threshold < 0 or start < 0 or ramp < 0:
        raise ValueError('Density pruning requires finite nonnegative threshold/start/ramp')
    if iteration < start:
        return 0.0
    return threshold * (min(1.0, (iteration - start) / ramp) if ramp else 1.0)


def density_keep_mask(density, density_threshold=0.0, *, alpha=None, alpha_threshold=0.0):
    """Union of enabled retention criteria; a disabled criterion cannot retain cells.

    With both criteria disabled this is a no-op. Non-finite values are errors,
    not empty space: silently culling them would conceal a failed optimization.
    """
    if any(not math.isfinite(x) or x < 0 for x in (density_threshold, alpha_threshold)):
        raise ValueError('Invalid density/alpha threshold')
    if not torch.isfinite(density).all():
        raise ValueError('Non-finite density during pruning')
    if density_threshold == 0 and alpha_threshold == 0:
        return torch.ones_like(density, dtype=torch.bool)
    keep = torch.zeros_like(density, dtype=torch.bool)
    if density_threshold > 0:
        keep |= density >= density_threshold
    if alpha_threshold > 0:
        if alpha is None or alpha.shape != density.shape or not torch.isfinite(alpha).all():
            raise ValueError('Invalid alpha during pruning')
        keep |= alpha >= alpha_threshold
    if not keep.any():
        raise ValueError('Density threshold would remove every tetrahedron')
    return keep
