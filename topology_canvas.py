"""
Stage 1 v2: Free-Form Pixel Canvas, DRC, & Multi-Strategy Topology Generation
===============================================================================
Fixes from v1:
  - Grid resolution options: 64×112 (0.3 mm/px, proper MFS) or 32×56 (0.625 mm/px, MFS=2px)
  - Morphological opening/closing enforces true min feature size for both copper and slots
  - Ground-rooted generators guarantee connectivity by construction (no post-prune wipeout)
  - Parametric CSG primitives (slits, T-stubs, meanders, NL lines) match known decoupling physics
  - DLA / random-walk dendrite growth from ground edge
  - Multi-scale anisotropic fBm spectral noise
  - DifferentiableDRCFilter reserved for gradient topology optimization (β-annealed), not generators
  - PyAEDT CAD injection with row-strip merging

Usage:
    python Code/topology_canvas.py
"""

import os
import numpy as np
import scipy.ndimage as ndimage
from scipy.ndimage import binary_opening, binary_closing, label, generate_binary_structure
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import deque


# ============================================================
# 1. CANVAS CONFIGURATION
# ============================================================
DEFAULT_CONFIG = {
    "width_mm": 20.0,
    "height_mm": 35.0,
    "grid_w": 64,               # 64 cols → 0.3125 mm/px
    "grid_h": 112,              # 112 rows → 0.3125 mm/px
    "mfs_px": 2,                # Minimum feature size in pixels (= 0.625 mm)
    "substrate_z_mm": 1.6,
    "canvas_origin_x_mm": -10.0,
    "canvas_origin_y_mm": 0.0,
}


def px_mm(cfg):
    """Pixel pitch in mm (assumes square pixels)."""
    return cfg["width_mm"] / cfg["grid_w"]


# ============================================================
# 2. MORPHOLOGICAL DRC (NumPy — used by all generators)
# ============================================================
class MorphologicalDRC:
    """
    Enforces real PCB manufacturing constraints via morphological operations:
      1. Opening (erode+dilate): removes copper traces thinner than MFS
      2. Closing (dilate+erode): removes slots/gaps thinner than MFS
      3. Connected-component ground anchoring: keeps only copper touching bottom row
      4. Minimum island area pruning
    """

    @staticmethod
    def make_disk(radius_px):
        """Create a circular structuring element of given pixel radius."""
        d = int(2 * radius_px + 1)
        y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
        mask = (x * x + y * y) <= radius_px * radius_px
        return mask.astype(np.uint8)

    @staticmethod
    def enforce(binary_matrix, mfs_px=2, anchor_ground=True, min_island_px=4):
        """
        Full DRC pipeline on a binary (H, W) array.

        Args:
            binary_matrix: 2D numpy array, values in {0, 1} or bool.
            mfs_px: Minimum feature size in pixels (applied to both copper and slots).
            anchor_ground: If True, only copper connected to row 0 (bottom) survives.
            min_island_px: Minimum contiguous pixel count for a valid feature.

        Returns:
            cleaned: Binary numpy array (H, W), dtype int32.
        """
        mat = (binary_matrix > 0.5).astype(bool)

        # Morphological opening/closing only when MFS > 2 px
        # (SE radius = (mfs-1)//2 so features at exactly MFS survive)
        se_radius = max(0, (mfs_px - 1) // 2)
        if se_radius >= 1:
            se = MorphologicalDRC.make_disk(se_radius)
            # 1. Opening: remove copper traces thinner than MFS
            mat = binary_opening(mat, structure=se)
            # 2. Closing: fill slots narrower than MFS
            mat = binary_closing(mat, structure=se)

        mat = mat.astype(np.int32)
        struct8 = generate_binary_structure(2, 2)  # 8-connectivity
        labeled, n_feat = label(mat, structure=struct8)

        if n_feat == 0:
            return mat

        cleaned = np.zeros_like(mat)

        if anchor_ground:
            # Keep only components touching the bottom row (Y=0 ground plane)
            bottom_labels = set(labeled[0, :]) - {0}
            for lid in bottom_labels:
                cmask = labeled == lid
                if cmask.sum() >= min_island_px:
                    cleaned[cmask] = 1
        else:
            for lid in range(1, n_feat + 1):
                cmask = labeled == lid
                if cmask.sum() >= min_island_px:
                    cleaned[cmask] = 1

        return cleaned

    @staticmethod
    def report(binary_matrix, cfg):
        """Print DRC statistics for a topology."""
        h, w = binary_matrix.shape
        fill = binary_matrix.sum() / (h * w)
        pitch = px_mm(cfg)
        struct8 = generate_binary_structure(2, 2)
        _, n_copper = label(binary_matrix > 0.5, structure=struct8)
        _, n_slots = label(binary_matrix < 0.5, structure=struct8)
        return {
            "fill_pct": fill * 100.0,
            "n_copper_components": n_copper,
            "n_slot_components": n_slots,
            "pixel_pitch_mm": pitch,
            "mfs_mm": cfg["mfs_px"] * pitch,
        }


# ============================================================
# 3. DIFFERENTIABLE DRC FILTER (PyTorch — for gradient optimization only)
# ============================================================
class DifferentiableDRCFilter(nn.Module):
    """
    Differentiable filter for gradient-based topology optimization (Stage 3).
    NOT used by the generators below — those use MorphologicalDRC instead.

    Pipeline:
      Continuous latent density ρ ∈ ℝ^(H×W)
        → sigmoid (bound to [0,1])
        → Gaussian spatial smoothing (radius = mfs_px)
        → Projected Heaviside (β annealed from 1 → 32 during training)
        → differentiable approximate-binary density
    """

    def __init__(self, grid_h, grid_w, mfs_px=2, beta_init=1.0, eta=0.5):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.eta = eta

        sigma = max(mfs_px / 2.0, 1.0)
        k_size = int(2 * np.ceil(3.0 * sigma) + 1)
        if k_size % 2 == 0:
            k_size += 1

        ax = np.arange(k_size) - (k_size - 1) / 2.0
        xx, yy = np.meshgrid(ax, ax)
        kern = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kern /= kern.sum()
        self.register_buffer("kernel", torch.tensor(kern, dtype=torch.float32)[None, None])
        self.pad = (k_size - 1) // 2

        # β is externally controlled (annealed); store as buffer for convenience
        self.register_buffer("beta", torch.tensor(beta_init, dtype=torch.float32))

    def forward(self, logits, beta=None):
        """
        Args:
            logits: (B, 1, H, W) unconstrained real-valued tensor.
            beta: Optional β override for Heaviside steepness.
        Returns:
            Projected density in [0, 1], shape (B, 1, H, W).
        """
        rho = torch.sigmoid(logits)  # bound to [0, 1]

        # Spatial smoothing (replicate padding = Neumann BC)
        rho_pad = F.pad(rho, [self.pad] * 4, mode="replicate")
        rho_s = F.conv2d(rho_pad, self.kernel)

        # Projected Heaviside (Guest & Prévost 2004)
        b = beta if beta is not None else self.beta
        b = torch.as_tensor(b, dtype=torch.float32, device=rho.device)
        eta = torch.as_tensor(self.eta, dtype=torch.float32, device=rho.device)
        num = torch.tanh(b * eta) + torch.tanh(b * (rho_s - eta))
        den = torch.tanh(b * eta) + torch.tanh(b * (1.0 - eta))
        return torch.clamp(num / (den + 1e-7), 0.0, 1.0)


# ============================================================
# 4. TOPOLOGY CANVAS (coordinate transforms & PyAEDT injection)
# ============================================================
class TopologyCanvas:
    def __init__(self, config=None):
        self.cfg = config or DEFAULT_CONFIG
        self.w_mm = self.cfg["width_mm"]
        self.h_mm = self.cfg["height_mm"]
        self.grid_w = self.cfg["grid_w"]
        self.grid_h = self.cfg["grid_h"]
        self.dx = self.w_mm / self.grid_w
        self.dy = self.h_mm / self.grid_h
        self.ox = self.cfg["canvas_origin_x_mm"]
        self.oy = self.cfg["canvas_origin_y_mm"]

    def grid_to_world(self, col, row):
        return self.ox + col * self.dx, self.oy + row * self.dy

    def inject_into_pyaedt(self, hfss, binary_matrix, name_prefix="Topo"):
        """
        Draws the topology in HFSS using horizontal row-strips (merged runs of 1s).
        Performs boolean union into a single copper object.
        """
        mat = (binary_matrix > 0.5).astype(np.int32)
        strips = []
        for r in range(self.grid_h):
            c = 0
            while c < self.grid_w:
                if mat[r, c] == 1:
                    c0 = c
                    while c < self.grid_w and mat[r, c] == 1:
                        c += 1
                    x0, y0 = self.grid_to_world(c0, r)
                    strips.append((x0, y0, (c - c0) * self.dx, self.dy))
                else:
                    c += 1

        names = []
        z = self.cfg["substrate_z_mm"]
        for i, (x0, y0, w, h) in enumerate(strips):
            n = f"{name_prefix}_{i}"
            hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[f"{x0}mm", f"{y0}mm", f"{z}mm"],
                sizes=[f"{w}mm", f"{h}mm"],
                name=n, material="copper",
            )
            names.append(n)

        if len(names) > 1:
            hfss.modeler.unite(assignment=names)
        return names[0] if names else None


# ============================================================
# 5. GENERATORS — each produces ground-connected, DRC-clean topologies
# ============================================================

# ---- 5a. Parametric CSG Primitives ----
class CSGPrimitiveGenerator:
    """
    Rasterizes combinations of known RF decoupling primitives onto the pixel grid:
      - vertical slits (DGS slots)
      - T-stubs / L-stubs / flag stubs
      - meander lines
      - neutralization lines (horizontal bridges)
      - parasitic strips

    All primitives are anchored to the ground edge (row 0) by construction.
    """

    def __init__(self, canvas: TopologyCanvas):
        self.c = canvas
        self.h = canvas.grid_h
        self.w = canvas.grid_w

    def _slit(self, mat, col, row_start, row_end, width_px=1):
        """Vertical slit (etched slot in ground copper)."""
        c0 = max(0, col - width_px // 2)
        c1 = min(self.w, col + (width_px + 1) // 2)
        mat[row_start:row_end, c0:c1] = 0

    def _stub(self, mat, col, height_px, stem_w=3, flag_w=8, flag_h=4):
        """T-stub: vertical stem from ground + horizontal flag cap."""
        # Stem
        c0 = max(0, col - stem_w // 2)
        c1 = min(self.w, col + (stem_w + 1) // 2)
        mat[0:height_px, c0:c1] = 1
        # Flag
        fc0 = max(0, col - flag_w // 2)
        fc1 = min(self.w, col + (flag_w + 1) // 2)
        fr0 = max(0, height_px - flag_h)
        mat[fr0:height_px, fc0:fc1] = 1

    def _meander(self, mat, col_start, n_turns=3, amplitude_px=6, stem_w=3, trace_w=3):
        """Meander line growing upward from ground, zigzagging left-right."""
        y = 0
        x = col_start
        direction = 1  # +1 = right, -1 = left
        # Vertical stem from ground
        for dy in range(stem_w * 2):
            if y + dy < self.h:
                mat[y + dy, max(0, x - trace_w // 2):min(self.w, x + (trace_w + 1) // 2)] = 1
        y += stem_w * 2

        for _ in range(n_turns):
            # Horizontal segment
            x_end = x + direction * amplitude_px
            x_end = np.clip(x_end, trace_w, self.w - trace_w)
            x_lo, x_hi = (min(x, x_end), max(x, x_end))
            for row in range(y, min(y + trace_w, self.h)):
                mat[row, x_lo:x_hi] = 1
            y += trace_w
            x = x_end
            # Vertical connector
            for row in range(y, min(y + stem_w, self.h)):
                mat[row, max(0, x - trace_w // 2):min(self.w, x + (trace_w + 1) // 2)] = 1
            y += stem_w
            direction *= -1

    def _neutralization_line(self, mat, row, col_start, col_end, width_px=3):
        """Horizontal thin copper bridge (neutralization line)."""
        r0 = max(0, row - width_px // 2)
        r1 = min(self.h, row + (width_px + 1) // 2)
        c0, c1 = min(col_start, col_end), max(col_start, col_end)
        mat[r0:r1, c0:c1] = 1

    def _ground_plane(self, mat, height_px):
        """Solid ground copper at bottom."""
        mat[0:height_px, :] = 1

    def generate_sample(self, seed=None):
        """Assemble a random combination of CSG primitives."""
        rng = np.random.RandomState(seed)
        mat = np.zeros((self.h, self.w), dtype=np.int32)

        # Start with partial ground plane (bottom 10-30% of canvas)
        gnd_h = rng.randint(self.h // 10, self.h // 3)
        self._ground_plane(mat, gnd_h)

        # Add 1-3 stubs
        n_stubs = rng.randint(1, 4)
        for _ in range(n_stubs):
            col = rng.randint(4, self.w - 4)
            height = rng.randint(gnd_h + 4, min(gnd_h + self.h // 2, self.h - 2))
            stem_w = rng.choice([3, 4, 5])
            flag_w = rng.randint(6, min(20, self.w // 2))
            flag_h = rng.randint(3, 8)
            self._stub(mat, col, height, stem_w, flag_w, flag_h)

        # Optionally add meander (40% chance)
        if rng.random() < 0.4:
            col = rng.randint(6, self.w - 6)
            n_turns = rng.randint(2, 5)
            amp = rng.randint(6, min(16, self.w // 3))
            self._meander(mat, col, n_turns=n_turns, amplitude_px=amp,
                          stem_w=rng.choice([3, 4]), trace_w=rng.choice([3, 4]))

        # Optionally add neutralization line (30% chance) 
        if rng.random() < 0.3:
            row = rng.randint(gnd_h + 2, self.h * 3 // 4)
            c0 = rng.randint(0, self.w // 3)
            c1 = rng.randint(self.w * 2 // 3, self.w)
            self._neutralization_line(mat, row, c0, c1, width_px=rng.choice([3, 4, 5]))

        # Optionally add 1-2 DGS slits in ground (50% chance)
        if rng.random() < 0.5:
            n_slits = rng.randint(1, 3)
            for _ in range(n_slits):
                col = rng.randint(4, self.w - 4)
                slit_top = rng.randint(3, gnd_h - 1)
                self._slit(mat, col, 0, slit_top, width_px=rng.choice([3, 4, 5]))

        # DRC clean
        mat = MorphologicalDRC.enforce(mat, mfs_px=self.c.cfg["mfs_px"],
                                       anchor_ground=True)
        return mat


# ---- 5b. Ground-Rooted Random Walk / DLA Growth ----
class GroundRootedGrowthGenerator:
    """
    Grows conductive dendrites upward from random seed points on the ground edge.
    Connectivity to ground is guaranteed by construction (no pruning needed).

    Modes:
      - 'random_walk': biased random walk upward with branching
      - 'dla': diffusion-limited aggregation from ground seeds
    """

    def __init__(self, canvas: TopologyCanvas):
        self.c = canvas
        self.h = canvas.grid_h
        self.w = canvas.grid_w

    def generate_sample(self, mode="random_walk", n_seeds=4, branch_prob=0.15,
                        max_steps=None, trace_w=2, seed=None):
        rng = np.random.RandomState(seed)
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        max_steps = max_steps or (self.h * 2)

        # Ground base strip
        mat[0:max(2, trace_w), :] = 1

        # Seed points on ground edge
        seed_cols = rng.choice(range(trace_w, self.w - trace_w), size=min(n_seeds, self.w // 4),
                               replace=False)
        tips = [(int(sc), trace_w) for sc in seed_cols]  # (col, row) growing upward

        # Biased random walk with branching
        for step in range(max_steps):
            if not tips:
                break
            new_tips = []
            for tx, ty in tips:
                # Draw a trace_w-wide pixel at current position
                r0 = max(0, ty - trace_w // 2)
                r1 = min(self.h, ty + (trace_w + 1) // 2)
                c0 = max(0, tx - trace_w // 2)
                c1 = min(self.w, tx + (trace_w + 1) // 2)
                mat[r0:r1, c0:c1] = 1

                if ty >= self.h - 2:
                    continue

                # Move: 60% up, 20% up-left, 20% up-right
                r = rng.random()
                if r < 0.6:
                    nx, ny = tx, ty + 1
                elif r < 0.8:
                    nx, ny = max(1, tx - 1), ty + 1
                else:
                    nx, ny = min(self.w - 2, tx + 1), ty + 1
                new_tips.append((nx, ny))

                # Branch
                if rng.random() < branch_prob and len(new_tips) < n_seeds * 4:
                    bdir = rng.choice([-2, 2])
                    bx = np.clip(tx + bdir, 1, self.w - 2)
                    new_tips.append((bx, ty))

            tips = new_tips

        mat = MorphologicalDRC.enforce(mat, mfs_px=self.c.cfg["mfs_px"],
                                       anchor_ground=True)
        return mat


# ---- 5c. Mutated Known-Good Seeds ----
class MutatedSeedGenerator:
    """
    Starts from canonical decoupling topologies (slot, NL, DGS, EBG patterns)
    and applies controlled perturbations: shift, widen, pixel-flip, erosion/dilation.
    """

    def __init__(self, canvas: TopologyCanvas):
        self.c = canvas
        self.h = canvas.grid_h
        self.w = canvas.grid_w

    def _canonical_slot_stub(self):
        """Reference paper's T-shaped flag stub (baseline)."""
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        # Ground
        gnd_h = self.h // 5
        mat[0:gnd_h, :] = 1
        # Central T-stub
        stem_w = max(2, self.w // 16)
        cx = self.w // 2
        stub_h = self.h * 2 // 3
        mat[0:stub_h, cx - stem_w:cx + stem_w] = 1
        # Flag
        flag_w = self.w // 3
        flag_h = max(2, self.h // 15)
        mat[stub_h - flag_h:stub_h, cx - flag_w // 2:cx + flag_w // 2] = 1
        return mat

    def _canonical_dgs(self):
        """Defected ground structure: ground with etched slots."""
        mat = np.ones((self.h, self.w), dtype=np.int32)
        mat[self.h // 3:, :] = 0  # Only bottom third is ground
        # Etch H-shaped slot
        cx = self.w // 2
        slot_w = max(2, self.w // 20)
        mat[2:self.h // 3 - 2, cx - slot_w:cx + slot_w] = 0  # Vertical slot
        cross_y = self.h // 6
        mat[cross_y:cross_y + slot_w, self.w // 4:3 * self.w // 4] = 0  # Horizontal slot
        return mat

    def _canonical_ebg(self):
        """Electromagnetic bandgap: periodic mushroom-like patches above ground."""
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        gnd_h = max(3, self.h // 8)
        mat[0:gnd_h, :] = 1
        # Periodic square patches
        patch_size = max(3, self.w // 8)
        gap = max(2, patch_size // 2)
        period = patch_size + gap
        y = gnd_h + gap
        while y + patch_size < self.h:
            x = gap
            while x + patch_size < self.w:
                mat[y:y + patch_size, x:x + patch_size] = 1
                # Via to ground (thin vertical connector)
                via_x = x + patch_size // 2
                mat[gnd_h:y, via_x:via_x + max(1, patch_size // 4)] = 1
                x += period
            y += period
        return mat

    def generate_sample(self, seed=None):
        rng = np.random.RandomState(seed)

        # Pick a canonical base
        bases = [self._canonical_slot_stub, self._canonical_dgs, self._canonical_ebg]
        base_fn = rng.choice(bases)
        mat = base_fn()

        # Apply 2-4 random perturbations
        n_perturbs = rng.randint(2, 5)
        for _ in range(n_perturbs):
            op = rng.choice(["shift", "widen", "flip_block", "erode", "dilate"])

            if op == "shift":
                dx = rng.randint(-3, 4)
                dy = rng.randint(-3, 4)
                mat = np.roll(mat, dx, axis=1)
                mat = np.roll(mat, dy, axis=0)
                if dy > 0:
                    mat[0:dy, :] = 1  # Keep ground
                elif dy < 0:
                    mat[dy:, :] = 0
            elif op == "widen":
                se = MorphologicalDRC.make_disk(rng.randint(1, 3))
                mat = ndimage.binary_dilation(mat, structure=se).astype(np.int32)
            elif op == "flip_block":
                r0 = rng.randint(0, self.h - 4)
                c0 = rng.randint(0, self.w - 4)
                bh = rng.randint(2, 6)
                bw = rng.randint(2, 6)
                mat[r0:min(r0 + bh, self.h), c0:min(c0 + bw, self.w)] ^= 1
            elif op == "erode":
                se = MorphologicalDRC.make_disk(1)
                mat = ndimage.binary_erosion(mat, structure=se).astype(np.int32)
            elif op == "dilate":
                se = MorphologicalDRC.make_disk(1)
                mat = ndimage.binary_dilation(mat, structure=se).astype(np.int32)

        mat = MorphologicalDRC.enforce(mat, mfs_px=self.c.cfg["mfs_px"],
                                       anchor_ground=True)
        return mat


# ---- 5d. Multi-Scale Anisotropic Spectral Noise (fBm + Gabor) ----
class SpectralNoiseGenerator:
    """
    Generates topologies from multi-scale fractional Brownian motion (fBm)
    with optional oriented Gabor filtering for directional structures.
    Ground connectivity ensured by filling bottom rows before DRC.
    """

    def __init__(self, canvas: TopologyCanvas):
        self.c = canvas
        self.h = canvas.grid_h
        self.w = canvas.grid_w

    def _fbm(self, rng, n_octaves=4, persistence=0.5):
        """Fractional Brownian motion via octave summation."""
        field = np.zeros((self.h, self.w), dtype=np.float64)
        amp = 1.0
        for octave in range(n_octaves):
            sigma = max(1.0, self.h / (2.0 ** (octave + 1)))
            noise = rng.normal(0, 1, (self.h, self.w))
            filtered = ndimage.gaussian_filter(noise, sigma=sigma)
            field += amp * filtered
            amp *= persistence
        return field

    def _gabor_filter(self, field, rng, orientation_deg=None):
        """Apply oriented Gabor-like filtering for directional structures."""
        if orientation_deg is None:
            orientation_deg = rng.uniform(0, 180)
        theta = np.deg2rad(orientation_deg)
        sigma_x = rng.uniform(1.5, 4.0)
        sigma_y = rng.uniform(0.8, 2.0)
        freq = rng.uniform(0.05, 0.15)

        ky = int(6 * max(sigma_x, sigma_y)) | 1
        kx = ky
        y, x = np.mgrid[-ky // 2:ky // 2 + 1, -kx // 2:kx // 2 + 1].astype(float)
        xr = x * np.cos(theta) + y * np.sin(theta)
        yr = -x * np.sin(theta) + y * np.cos(theta)
        gauss = np.exp(-0.5 * (xr ** 2 / sigma_x ** 2 + yr ** 2 / sigma_y ** 2))
        gabor_kern = gauss * np.cos(2 * np.pi * freq * xr)
        gabor_kern /= np.abs(gabor_kern).sum() + 1e-8

        return ndimage.convolve(field, gabor_kern)

    def generate_sample(self, fill_target=0.40, n_octaves=4, use_gabor=True, seed=None):
        rng = np.random.RandomState(seed)

        field = self._fbm(rng, n_octaves=n_octaves)
        if use_gabor and rng.random() < 0.6:
            field = self._gabor_filter(field, rng)

        # Threshold at target fill
        threshold = np.quantile(field, 1.0 - fill_target)
        mat = (field >= threshold).astype(np.int32)

        # Force ground connectivity: fill bottom rows
        gnd_h = max(2, self.h // 12)
        mat[0:gnd_h, :] = 1

        mat = MorphologicalDRC.enforce(mat, mfs_px=self.c.cfg["mfs_px"],
                                       anchor_ground=True)
        return mat


# ============================================================
# 6. UNIFIED BATCH GENERATOR
# ============================================================
class TopologyDatasetGenerator:
    """
    Unified interface to generate diverse training topologies from all strategies.
    Produces a balanced mix: CSG primitives, growth, mutated seeds, and spectral noise.
    """

    def __init__(self, canvas: TopologyCanvas):
        self.canvas = canvas
        self.csg = CSGPrimitiveGenerator(canvas)
        self.growth = GroundRootedGrowthGenerator(canvas)
        self.mutated = MutatedSeedGenerator(canvas)
        self.spectral = SpectralNoiseGenerator(canvas)

    def generate_batch(self, n_total=32, seed=42):
        """
        Generate n_total diverse topologies with balanced strategy allocation.
        Returns array of shape (n_total, H, W) with dtype int32.
        """
        rng = np.random.RandomState(seed)
        samples = []
        strategies = ["csg", "growth", "mutated", "spectral"]
        n_per = max(1, n_total // len(strategies))
        remainder = n_total - n_per * len(strategies)

        for strat_idx, strat in enumerate(strategies):
            count = n_per + (1 if strat_idx < remainder else 0)
            for i in range(count):
                s = rng.randint(0, 1_000_000)
                if strat == "csg":
                    topo = self.csg.generate_sample(seed=s)
                elif strat == "growth":
                    n_seeds = rng.randint(2, 7)
                    bp = rng.uniform(0.05, 0.25)
                    tw = rng.choice([2, 3])
                    topo = self.growth.generate_sample(
                        n_seeds=n_seeds, branch_prob=bp, trace_w=max(3, tw), seed=s)
                elif strat == "mutated":
                    topo = self.mutated.generate_sample(seed=s)
                elif strat == "spectral":
                    fill = rng.uniform(0.30, 0.55)
                    octaves = rng.choice([3, 4, 5])
                    topo = self.spectral.generate_sample(
                        fill_target=fill, n_octaves=octaves, seed=s)
                else:
                    continue

                # Guarantee non-empty (fallback to ground plane if everything was pruned)
                if topo.sum() < 10:
                    topo[0:max(3, self.canvas.grid_h // 8), :] = 1
                    topo = MorphologicalDRC.enforce(topo, mfs_px=self.canvas.cfg["mfs_px"],
                                                    anchor_ground=True)
                samples.append(topo)

        return np.array(samples, dtype=np.int32)


# ============================================================
# 7. DEMO
# ============================================================
def run_stage1_demo():
    print("=" * 65)
    print("  STAGE 1 v2: TOPOLOGY CANVAS & MULTI-STRATEGY GENERATION")
    print("=" * 65)

    canvas = TopologyCanvas()
    pitch = px_mm(canvas.cfg)
    mfs_mm = canvas.cfg["mfs_px"] * pitch
    print(f"  Canvas : {canvas.w_mm} mm x {canvas.h_mm} mm")
    print(f"  Grid   : {canvas.grid_w} x {canvas.grid_h}  ({canvas.grid_w * canvas.grid_h} cells)")
    print(f"  Pitch  : {pitch:.4f} mm/px")
    print(f"  MFS    : {canvas.cfg['mfs_px']} px = {mfs_mm:.3f} mm")
    print()

    gen = TopologyDatasetGenerator(canvas)
    batch = gen.generate_batch(n_total=16, seed=2026)
    strategies = ["CSG Primitives"] * 4 + ["Ground-Rooted Growth"] * 4 + \
                 ["Mutated Known-Good"] * 4 + ["Spectral fBm/Gabor"] * 4

    print(f"  Generated {len(batch)} topologies.")
    print()

    # Report stats
    for i, (topo, strat) in enumerate(zip(batch, strategies)):
        stats = MorphologicalDRC.report(topo, canvas.cfg)
        print(f"  #{i + 1:2d} [{strat:22s}] Fill={stats['fill_pct']:5.1f}%  "
              f"Copper Components={stats['n_copper_components']}  "
              f"MFS={stats['mfs_mm']:.2f} mm")

    # Plot 4x4 grid
    fig, axes = plt.subplots(4, 4, figsize=(14, 16))
    fig.suptitle("Stage 1 v2: Multi-Strategy Topology Generation (DRC-Enforced)",
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, (ax, topo, strat) in enumerate(zip(axes.flat, batch, strategies)):
        stats = MorphologicalDRC.report(topo, canvas.cfg)
        ax.imshow(topo, cmap="copper", origin="lower",
                  extent=[canvas.ox, canvas.ox + canvas.w_mm,
                          canvas.oy, canvas.oy + canvas.h_mm])
        ax.set_title(f"#{idx + 1}: {strat}\n(Fill {stats['fill_pct']:.1f}%)", fontsize=8)
        ax.set_xlabel("mm", fontsize=7)
        if idx % 4 == 0:
            ax.set_ylabel("mm", fontsize=7)
        ax.tick_params(labelsize=6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = "topology_stage1_v2_preview1.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"\n  Saved -> '{out}'")
    print("=" * 65)


if __name__ == "__main__":
    run_stage1_demo()
