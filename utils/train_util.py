import cv2
import math
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from data.camera import Camera
from delaunay_rasterization.internal.alphablend_tiled_slang import render_constant
from delaunay_rasterization.internal.alphablend_tiled_slang_interp import AlphaBlendTiledRender
from delaunay_rasterization.internal.alphablend_tiled_slang_interval import AlphaBlendTiledRenderInterval
from delaunay_rasterization.internal.render_grid import RenderGrid
from delaunay_rasterization.internal.tile_shader_slang import vertex_and_tile_shader
import time
from icecream import ic

cmap = plt.get_cmap("jet")

@torch.no_grad
def render_debug(render_tensor, model, camera, density_multi=1, tile_size=4):
    # 1. Fetch current model features.
    # We need this to get the correct density and tensor layout (N, FeatureDim).
    _, features = model.get_cell_values(camera)
    
    # 2. Clone the features to create our debug cell_values.
    # Layout matches 'activate_output': [Density (0), RGB (1-3), Gradients (4-6), Attributes (7+)]
    cell_values = features.clone()

    # 3. Process the input render_tensor (the data you want to visualize).
    if render_tensor.shape[1] == 1:
        # For scalar fields: Normalize and apply Colormap
        tensor_min, tensor_max = render_tensor.min(), torch.quantile(render_tensor, 0.99)
        normalized_tensor = ((render_tensor - tensor_min) / (tensor_max - tensor_min)).clip(0, 1)
        
        # cmap returns RGBA numpy array, we need RGB tensor
        rgb_values = torch.as_tensor(
            cmap(normalized_tensor.reshape(-1).cpu().numpy())[:, :3]
        ).float().to(features.device)
        cell_values[:, 1:4] = rgb_values
    else:
        # For RGB/RGBA fields: Take the first 3 channels
        cell_values[:, 0:4] = render_tensor

    cell_values[:, 0] = cell_values[:, 0] * density_multi

    # Set RGB (Indices 1-3): Overwrite with the debug colors

    # Set Gradients (Indices 4-6): Zero them out as requested
    if cell_values.shape[1] >= 7:
        cell_values[:, 4:7] = 0.0

    # 5. Delegate to the main 'render' function.
    render_pkg = render(
        camera, 
        model, 
        cell_values=cell_values, 
        tile_size=tile_size
    )

    image = render_pkg['render'].cpu()[:3]
    del render_pkg, render_tensor, cell_values, features
    return image

def render(camera: Camera, model, cell_values=None, tile_size=4, min_t=0.1,
           scene_scaling=1, clip_multi=0, ray_jitter=None,
           use_interval=False, query=None, vertex_normals=None,
           stochastic_subpixel=False, stochastic_seed=0, **kwargs):
    """Rasterize ``camera``.

    ``query``: a :class:`utils.model_query.ModelQuery` built by the caller
    (the query-once pattern -- one iNGP pass shared by rasterizer, vertex
    normals, densify criteria, and any other consumer). When ``None`` the
    query is built here, which also covers legacy callers passing
    ``cell_values=`` explicitly (their tables are honored unchanged and
    normals fall back to the model property, bit-identical to the old path).
    """
    from utils.model_query import prepare_query
    from utils.section_prof import section
    device = model.device
    if ray_jitter is None:
        ray_jitter = 0.5*torch.ones((camera.image_height, camera.image_width, 2), device=device)
    else:
        assert(ray_jitter.shape[0] == camera.image_height)
        assert(ray_jitter.shape[1] == camera.image_width)
        assert(ray_jitter.shape[2] == 2)
    vertices = model.vertices

    if query is None:
        query = prepare_query(camera, model, tile_size=tile_size, min_t=min_t,
                              cell_values=cell_values,
                              vertex_normals=vertex_normals,
                              stochastic_subpixel=stochastic_subpixel,
                              stochastic_seed=stochastic_seed)
    render_grid = query.render_grid
    tcam = query.tcam
    sorted_tetra_idx = query.sorted_tetra_idx
    tile_ranges = query.tile_ranges
    circumcenter = query.circumcenter
    mask = query.mask
    cell_values = query.cell_values
    vertex_normals = query.vertex_normals
    extras = {}

    if use_interval:
        with section('render/alphablend'):
            image_rgb, xyzd_img, distortion_img, median_depth_img = AlphaBlendTiledRenderInterval.apply(
                sorted_tetra_idx,
                tile_ranges,
                model.indices,
                vertices,
                vertex_normals,
                cell_values,
                render_grid,
                tcam,
                ray_jitter,
                model.additional_attr)
        tet_alive = torch.zeros((model.indices.shape[0],), dtype=bool, device=device)
    else:
        with section('render/alphablend'):
            image_rgb, xyzd_img, distortion_img, tet_alive, median_depth_img = AlphaBlendTiledRender.apply(
                sorted_tetra_idx,
                tile_ranges,
                model.indices,
                vertices,
                vertex_normals,
                cell_values,
                render_grid,
                tcam,
                ray_jitter,
                model.additional_attr)
    alpha = image_rgb.permute(2,0,1)[3, ...].exp()
    total_density = (distortion_img[:, :, 2]**2).clip(min=1e-6)
    distortion_loss = (((distortion_img[:, :, 0] - distortion_img[:, :, 1]) + distortion_img[:, :, 4]) / total_density).clip(min=0)

    # unrotate the xyz part of the xyzd_img
    rotated = xyzd_img[..., :3].reshape(-1, 3) @ camera.world_view_transform[:3, :3].to(device)
    rxyzd_img = torch.cat([rotated.reshape(xyzd_img[..., :3].shape), xyzd_img[..., 3:]], dim=-1)
    
    if os.environ.get("DSPLAT_WHITE_BG", "0") == "1":
        # White-background protocol: composite leftover transmittance onto
        # white instead of masking the prediction by GT alpha (which leaks GT
        # into the render and leaves empty space unsupervised).
        rendered_rgb = image_rgb.permute(2,0,1)[:3, ...] + alpha[None]
    else:
        rendered_rgb = image_rgb.permute(2,0,1)[:3, ...] * camera.gt_alpha_mask.to(device)
    render_pkg = {
        'aux': image_rgb.permute(2,0,1)[4:, ...] * camera.gt_alpha_mask.to(device),
        'render': rendered_rgb,
        'alpha': alpha,
        'distortion_loss': distortion_loss.mean(),
        'mask': mask,
        'xyzd': rxyzd_img,
        'median_depth': median_depth_img[..., 0].unsqueeze(0),
        'weight_square': image_rgb.permute(2,0,1)[4:5, ...],
        "cell_values": cell_values,
        **extras
    }
    return render_pkg

def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """
    lr_init = max(lr_init, 1e-20)
    lr_final = max(lr_final, 1e-20)

    def helper(step):
        if max_steps == 0:
            return lr_init
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper


def pad_hw2even(h, w):
    return int(math.ceil(h / 2))*2, int(math.ceil(w / 2))*2

def pad_image2even(im, fnp=np):
    h, w = im.shape[:2]
    nh, nw = pad_hw2even(h, w)
    im_full = fnp.zeros((nh, nw, 3), dtype=im.dtype)
    im_full[:h, :w] = im
    return im_full

class SpikingLR:
    def __init__(self, duration, max_steps, base_function,
                 peak_start, peak_interval, peak_end,
                 peak_lr_init, peak_lr_final):
        self.duration = duration
        self.base_function = base_function
        self.max_steps = max_steps

        self.peak_start = peak_start
        self.peak_interval = peak_interval
        self.peak_end = peak_end

        self.peak_lr_init = peak_lr_init
        self.peak_lr_final = peak_lr_final

    def peak_height_fn(self, i):
        return i / self.max_steps * (self.peak_lr_final - self.peak_lr_init) + self.peak_lr_init
        # return self.peak_lr_init
    
    def peak_fn(self, step, height):
        t = np.clip(step / self.duration, 0, 1)
        log_lerp = np.exp(np.log(max(height, 1e-20)) * (1 - t) + np.log(1e-6) * t)
        return log_lerp
        # return height * math.exp(-step * 6/self.duration + 2/self.duration) / math.exp(2/self.duration)

    def __call__(self, iteration):
        base_f = self.base_function(iteration)
        if self.duration <= 0:
            return base_f
        if iteration < self.peak_start:
            return base_f
        elif iteration > self.peak_end:
            last_peak = iteration - self.peak_end
        else:
            last_peak = (iteration - self.peak_start) % self.peak_interval
        peak_ind = iteration - last_peak
        height = self.peak_height_fn(peak_ind) - self.base_function(peak_ind)
        return base_f + self.peak_fn(last_peak, height)

class SimpleSampler:
    def __init__(self, total_num_samples, batch_size, device):
        self.total_num_samples = total_num_samples
        self.batch_size = batch_size
        self.curr = total_num_samples
        self.ids = None
        self.device = device

    def nextids(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        self.curr += batch_size
        if self.curr + batch_size > self.total_num_samples:
            # self.ids = torch.LongTensor(np.random.permutation(self.total_num_samples))
            self.ids = torch.randperm(self.total_num_samples, dtype=torch.long, device=self.device)
            self.curr = 0
        ids = self.ids[self.curr : self.curr + batch_size]
        return ids
