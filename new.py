"""
Stage 1 v3: Pixel Canvas, True-MFS DRC & Multi-Strategy Topology Generation
===========================================================================
Changes vs v2:
  - DRC: square-SE opening/closing with edge padding -> MFS is now enforced for
    any mfs_px >= 2 (v2 silently skipped it at mfs_px=2). Iterated to a fixpoint.
    New `violations()` measures remaining copper/slot MFS violations.
  - Config is a dataclass; all RNG use is seeded and local (reproducible).
  - Growth generator: real DLA mode implemented; stale `max(3, tw)` bug removed.
  - Mutated seeds: no np.roll wraparound; EBG vias / DGS slots respect MFS.
  - CSG: slits cut before stubs (stubs no longer severed); meander ends padded.
  - Dataset generator: returns strategy labels, rejects trivial (ground-only)
    and duplicate samples, optional left-right mirror symmetry, saves .npz.
  - HFSS injection: greedy rectangle merging (row-runs fused vertically)
    -> far fewer CAD objects than row strips.

Usage:
    python topology_canvas.py
"""

from dataclasses import dataclass
import numpy as np
import scipy.ndimage as ndimage
from scipy.ndimage import binary_opening, binary_closing, label, generate_binary_structure
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. CANVAS CONFIGURATION
# ============================================================
@dataclass
class CanvasConfig:
    width_mm: float = 20.0
    height_mm: float = 35.0
    grid_w: int = 64              # 0.3125 mm/px
    grid_h: int = 112             # 0.3125 mm/px
    mfs_px: int = 2               # min feature size (copper AND slot), pixels
    substrate_z_mm: float = 1.6
    origin_x_mm: float = -10.0
    origin_y_mm: float = 0.0

    @property
    def pitch_x(self):
        return self.width_mm / self.grid_w

    @property
    def pitch_y(self):
        return self.height_mm / self.grid_h

    @property
    def mfs_mm(self):
        return self.mfs_px * min(self.pitch_x, self.pitch_y)


DEFAULT_CONFIG = CanvasConfig()
S8 = generate_binary_structure(2, 2)  # 8-connectivity


# ============================================================
# 2. MORPHOLOGICAL DRC
# ============================================================
def _pad_op(op, mat, se):
    """Apply a morphological op with edge-replicated padding so canvas borders
    don't count as empty space (avoids eroding ground/edge features)."""
    p = max(se.shape)
    padded = np.pad(mat, p, mode="edge")
    return op(padded, structure=se)[p:-p, p:-p]


class MorphologicalDRC:
    """
    1. Opening  (square SE = MFS): removes copper narrower than MFS
    2. Closing  (square SE = MFS): fills slots narrower than MFS
       (1+2 iterated until stable)
    3. Ground anchoring: only copper connected to row 0 survives
    4. Island pruning: components smaller than min_island_px are dropped
    """

    @staticmethod
    def make_disk(radius_px):
        y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
        return (x * x + y * y <= radius_px * radius_px).astype(np.uint8)

    @staticmethod
    def enforce(binary_matrix, mfs_px=2, anchor_ground=True,
                min_island_px=None, max_iter=8):
        m = np.asarray(binary_matrix) > 0.5
        min_island_px = min_island_px if min_island_px is not None else mfs_px ** 2

        if mfs_px >= 2:
            se = np.ones((mfs_px, mfs_px), dtype=bool)
            for _ in range(max_iter):
                prev = m
                m = _pad_op(binary_closing, m, se)
                m = _pad_op(binary_opening, m, se)
                if np.array_equal(m, prev):
                    break

        labeled, n = label(m, structure=S8)
        if n == 0:
            return np.zeros(m.shape, dtype=np.int32)

        sizes = ndimage.sum(m, labeled, index=np.arange(1, n + 1))
        keep = sizes >= min_island_px
        if anchor_ground:
            touches = np.zeros(n, dtype=bool)
            touches[np.unique(labeled[0, :])[np.unique(labeled[0, :]) > 0] - 1] = True
            keep &= touches
        lut = np.concatenate([[False], keep])
        return lut[labeled].astype(np.int32)

    @staticmethod
    def violations(binary_matrix, mfs_px=2):
        """Count pixels violating MFS (copper too thin, slot too thin)."""
        m = np.asarray(binary_matrix) > 0.5
        if mfs_px < 2:
            return {"thin_copper_px": 0, "thin_slot_px": 0}
        se = np.ones((mfs_px, mfs_px), dtype=bool)
        thin_cu = m & ~_pad_op(binary_opening, m, se)
        thin_slot = ~m & ~_pad_op(binary_opening, ~m, se)
        return {"thin_copper_px": int(thin_cu.sum()), "thin_slot_px": int(thin_slot.sum())}

    @staticmethod
    def report(binary_matrix, cfg):
        m = np.asarray(binary_matrix) > 0.5
        _, n_cu = label(m, structure=S8)
        _, n_sl = label(~m, structure=S8)
        out = {
            "fill_pct": 100.0 * m.mean(),
            "n_copper_components": n_cu,
            "n_slot_components": n_sl,
            "pixel_pitch_mm": cfg.pitch_x,
            "mfs_mm": cfg.mfs_mm,
        }
        out.update(MorphologicalDRC.violations(m, cfg.mfs_px))
        return out


# ============================================================
# 3. DIFFERENTIABLE DRC FILTER (for Stage 3 gradient optimization)
# ============================================================
class DifferentiableDRCFilter(nn.Module):
    """
    logits -> sigmoid -> Gaussian smoothing (radius ~ MFS) -> projected Heaviside.
    Anneal beta (e.g. 1 -> 32) via `set_beta`. Not used by the generators.
    """

    def __init__(self, mfs_px=2, beta_init=1.0, eta=0.5):
        super().__init__()
        self.eta = eta
        sigma = max(mfs_px / 2.0, 1.0)
        k = int(2 * np.ceil(3.0 * sigma) + 1)
        ax = np.arange(k) - (k - 1) / 2.0
        xx, yy = np.meshgrid(ax, ax)
        kern = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kern /= kern.sum()
        self.register_buffer("kernel", torch.tensor(kern, dtype=torch.float32)[None, None])
        self.register_buffer("beta", torch.tensor(float(beta_init)))
        self.pad = (k - 1) // 2

    def set_beta(self, beta):
        self.beta.fill_(float(beta))

    def forward(self, logits, beta=None):
        rho = torch.sigmoid(logits)
        rho = F.conv2d(F.pad(rho, [self.pad] * 4, mode="replicate"), self.kernel)
        b = self.beta if beta is None else torch.as_tensor(beta, dtype=rho.dtype, device=rho.device)
        eta = self.eta
        num = torch.tanh(b * eta) + torch.tanh(b * (rho - eta))
        den = torch.tanh(b * eta) + torch.tanh(b * (1.0 - eta))
        return torch.clamp(num / (den + 1e-7), 0.0, 1.0)


# ============================================================
# 4. TOPOLOGY CANVAS (coordinates + PyAEDT injection)
# ============================================================
class TopologyCanvas:
    def __init__(self, config: CanvasConfig = None):
        self.cfg = config or DEFAULT_CONFIG
        self.w_mm, self.h_mm = self.cfg.width_mm, self.cfg.height_mm
        self.grid_w, self.grid_h = self.cfg.grid_w, self.cfg.grid_h
        self.dx, self.dy = self.cfg.pitch_x, self.cfg.pitch_y
        self.ox, self.oy = self.cfg.origin_x_mm, self.cfg.origin_y_mm

    def grid_to_world(self, col, row):
        return self.ox + col * self.dx, self.oy + row * self.dy

    @staticmethod
    def merge_rectangles(mat):
        """Greedy merge: horizontal runs identical in consecutive rows are fused.
        Returns list of (c0, r0, c1, r1) half-open pixel rectangles."""
        mat = np.asarray(mat) > 0.5
        rects, active = [], {}
        for r in range(mat.shape[0] + 1):
            runs = set()
            if r < mat.shape[0]:
                row = np.concatenate([[0], mat[r].astype(np.int8), [0]])
                d = np.diff(row)
                runs = set(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
            for run in list(active):
                if run not in runs:
                    rects.append((run[0], active.pop(run), run[1], r))
            for run in runs:
                active.setdefault(run, r)
        return rects

    def inject_into_pyaedt(self, hfss, binary_matrix, name_prefix="Topo"):
        rects = self.merge_rectangles(binary_matrix)
        z = self.cfg.substrate_z_mm
        names = []
        for i, (c0, r0, c1, r1) in enumerate(rects):
            x0, y0 = self.grid_to_world(c0, r0)
            n = f"{name_prefix}_{i}"
            hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[f"{x0}mm", f"{y0}mm", f"{z}mm"],
                sizes=[f"{(c1 - c0) * self.dx}mm", f"{(r1 - r0) * self.dy}mm"],
                name=n, material="copper")
            names.append(n)
        if len(names) > 1:
            hfss.modeler.unite(assignment=names)
        return names[0] if names else None


# ============================================================
# 5. GENERATORS (all return DRC-clean, ground-anchored int32 (H, W))
# ============================================================
class _Base:
    def __init__(self, canvas: TopologyCanvas):
        self.c = canvas
        self.h, self.w = canvas.grid_h, canvas.grid_w
        self.mfs = canvas.cfg.mfs_px

    def _drc(self, mat):
        return MorphologicalDRC.enforce(mat, mfs_px=self.mfs, anchor_ground=True)


# ---- 5a. Parametric CSG primitives ----
class CSGPrimitiveGenerator(_Base):
    def _slit(self, mat, col, row_end, width_px):
        c0 = max(0, col - width_px // 2)
        c1 = min(self.w, col + (width_px + 1) // 2)
        mat[0:row_end, c0:c1] = 0

    def _stub(self, mat, col, height_px, stem_w, flag_w, flag_h):
        c0, c1 = max(0, col - stem_w // 2), min(self.w, col + (stem_w + 1) // 2)
        mat[0:height_px, c0:c1] = 1
        fc0, fc1 = max(0, col - flag_w // 2), min(self.w, col + (flag_w + 1) // 2)
        mat[max(0, height_px - flag_h):height_px, fc0:fc1] = 1

    def _meander(self, mat, col, n_turns, amp, stem_w, trace_w):
        h, w = self.h, self.w
        half = trace_w // 2
        y, x, d = stem_w * 2, col, 1
        mat[0:y, max(0, x - half):min(w, x + trace_w - half)] = 1
        for _ in range(n_turns):
            x_end = int(np.clip(x + d * amp, trace_w, w - trace_w))
            lo, hi = min(x, x_end) - half, max(x, x_end) + trace_w - half
            mat[y:min(y + trace_w, h), max(0, lo):min(w, hi)] = 1
            y += trace_w
            x = x_end
            mat[y:min(y + stem_w, h), max(0, x - half):min(w, x + trace_w - half)] = 1
            y += stem_w
            d = -d
            if y >= h - 2:
                break

    def _neutralization_line(self, mat, row, c0, c1, width_px):
        r0, r1 = max(0, row - width_px // 2), min(self.h, row + (width_px + 1) // 2)
        mat[r0:r1, min(c0, c1):max(c0, c1)] = 1

    def generate_sample(self, seed=None):
        rng = np.random.RandomState(seed)
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        gnd_h = rng.randint(self.h // 10, self.h // 3)
        mat[0:gnd_h, :] = 1

        # DGS slits first so stubs/meanders are never severed
        if rng.random() < 0.5:
            for _ in range(rng.randint(1, 3)):
                self._slit(mat, rng.randint(4, self.w - 4),
                           rng.randint(3, max(4, gnd_h - 1)), rng.choice([3, 4, 5]))

        for _ in range(rng.randint(1, 4)):
            col = rng.randint(4, self.w - 4)
            height = rng.randint(gnd_h + 4, min(gnd_h + self.h // 2, self.h - 2))
            self._stub(mat, col, height, rng.choice([3, 4, 5]),
                       rng.randint(6, min(20, self.w // 2)), rng.randint(3, 8))

        if rng.random() < 0.4:
            self._meander(mat, rng.randint(6, self.w - 6), rng.randint(2, 5),
                          rng.randint(6, min(16, self.w // 3)),
                          rng.choice([3, 4]), rng.choice([3, 4]))

        if rng.random() < 0.3:
            self._neutralization_line(mat, rng.randint(gnd_h + 2, self.h * 3 // 4),
                                      rng.randint(0, self.w // 3),
                                      rng.randint(self.w * 2 // 3, self.w),
                                      rng.choice([3, 4, 5]))
        return self._drc(mat)


# ---- 5b. Ground-rooted growth (random walk / DLA) ----
class GroundRootedGrowthGenerator(_Base):
    def _stamp(self, mat, x, y, tw):
        mat[max(0, y - tw // 2):min(self.h, y + (tw + 1) // 2),
            max(0, x - tw // 2):min(self.w, x + (tw + 1) // 2)] = 1

    def _random_walk(self, mat, rng, n_seeds, branch_prob, tw):
        # seeds spaced >= 3*tw apart so traces don't fuse into a blob
        cands, cols = list(rng.permutation(np.arange(tw + 1, self.w - tw - 1))), []
        for c in cands:
            if all(abs(c - o) >= 3 * tw for o in cols):
                cols.append(c)
            if len(cols) >= n_seeds:
                break
        tips = [(int(c), tw) for c in cols]
        for _ in range(self.h * 2):
            if not tips:
                break
            new = []
            for tx, ty in tips:
                self._stamp(mat, tx, ty, tw)
                if ty >= self.h - 2:
                    continue
                r = rng.random()
                nx = tx if r < 0.7 else (max(1, tx - 1) if r < 0.85 else min(self.w - 2, tx + 1))
                new.append((nx, ty + 1))
                if rng.random() < branch_prob and len(new) < n_seeds * 2:
                    new.append((int(np.clip(tx + rng.choice([-1, 1]) * 2 * tw, 1, self.w - 2)), ty))
            tips = new

    def _dla(self, mat, rng, n_particles, tw):
        """Particles launched above the cluster, drift downward, stick on contact."""
        h, w = self.h, self.w
        top = tw + 2
        for _ in range(n_particles):
            x, y = int(rng.randint(2, w - 2)), min(h - 2, top + 8)
            for _ in range(3000):
                dxy = rng.choice(4, p=[0.25, 0.25, 0.2, 0.3])  # L, R, up, down
                x = int(np.clip(x + (-1 if dxy == 0 else 1 if dxy == 1 else 0), 1, w - 2))
                y = int(np.clip(y + (1 if dxy == 2 else -1 if dxy == 3 else 0), 1, h - 2))
                if mat[max(0, y - tw // 2 - 1):y + tw // 2 + 2, max(0, x - tw // 2 - 1):x + tw // 2 + 2].any() and not mat[y, x]:
                    self._stamp(mat, x, y, tw)
                    top = max(top, min(h - 10, y + 2))
                    break

    def generate_sample(self, mode="random_walk", n_seeds=4, branch_prob=0.15,
                        trace_w=3, n_particles=100, seed=None):
        rng = np.random.RandomState(seed)
        tw = max(trace_w, self.mfs)
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        mat[0:max(tw, 3), :] = 1
        if mode == "dla":
            self._dla(mat, rng, n_particles, tw)
        else:
            self._random_walk(mat, rng, n_seeds, branch_prob, tw)
        return self._drc(mat)


# ---- 5c. Mutated known-good seeds ----
class MutatedSeedGenerator(_Base):
    def _canonical_slot_stub(self):
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        mat[0:self.h // 5, :] = 1
        stem = max(self.mfs, self.w // 16)
        cx, stub_h = self.w // 2, self.h * 2 // 3
        mat[0:stub_h, cx - stem:cx + stem] = 1
        fw, fh = self.w // 3, max(self.mfs, self.h // 15)
        mat[stub_h - fh:stub_h, cx - fw // 2:cx + fw // 2] = 1
        return mat

    def _canonical_dgs(self):
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        mat[0:self.h // 3, :] = 1
        cx, sw = self.w // 2, max(self.mfs, self.w // 20)
        mat[2:self.h // 3 - 2, cx - sw:cx + sw] = 0
        cy = self.h // 6
        mat[cy:cy + sw, self.w // 4:3 * self.w // 4] = 0
        return mat

    def _canonical_ebg(self):
        mat = np.zeros((self.h, self.w), dtype=np.int32)
        g = max(3, self.h // 8)
        mat[0:g, :] = 1
        ps = max(3, self.w // 8)
        gap = max(self.mfs, ps // 2)
        period = ps + gap
        vw = max(self.mfs, ps // 4)
        y = g + gap
        while y + ps < self.h:
            x = gap
            while x + ps < self.w:
                mat[y:y + ps, x:x + ps] = 1
                vx = x + ps // 2 - vw // 2
                mat[g:y, vx:vx + vw] = 1
                x += period
            y += period
        return mat

    @staticmethod
    def _shift(mat, dx, dy):
        """Non-wrapping shift; bottom rows are refilled from the original ground row."""
        out = np.zeros_like(mat)
        h, w = mat.shape
        ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
        xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        out[yd, xd] = mat[ys, xs]
        if dy > 0:
            out[:dy, :] = mat[0:1, :]
        return out

    def generate_sample(self, seed=None):
        rng = np.random.RandomState(seed)
        bases = [self._canonical_slot_stub, self._canonical_dgs, self._canonical_ebg]
        mat = bases[rng.randint(len(bases))]()

        for _ in range(rng.randint(2, 5)):
            op = rng.choice(["shift", "widen", "flip_block", "erode", "dilate"])
            if op == "shift":
                mat = self._shift(mat, rng.randint(-3, 4), rng.randint(-3, 4))
            elif op == "widen":
                mat = ndimage.binary_dilation(mat, MorphologicalDRC.make_disk(rng.randint(1, 3))).astype(np.int32)
            elif op == "flip_block":
                r0, c0 = rng.randint(0, self.h - 4), rng.randint(0, self.w - 4)
                mat[r0:r0 + rng.randint(2, 6), c0:c0 + rng.randint(2, 6)] ^= 1
            elif op == "erode":
                mat = ndimage.binary_erosion(mat, MorphologicalDRC.make_disk(1)).astype(np.int32)
            else:
                mat = ndimage.binary_dilation(mat, MorphologicalDRC.make_disk(1)).astype(np.int32)
        return self._drc(mat)


# ---- 5d. Spectral noise (fBm + Gabor) ----
class SpectralNoiseGenerator(_Base):
    def _fbm(self, rng, n_octaves, persistence=0.5):
        field = np.zeros((self.h, self.w))
        amp = 1.0
        for o in range(n_octaves):
            sigma = max(1.0, self.h / 2.0 ** (o + 1))
            field += amp * ndimage.gaussian_filter(rng.normal(0, 1, (self.h, self.w)), sigma)
            amp *= persistence
        return field

    def _gabor(self, field, rng):
        theta = np.deg2rad(rng.uniform(0, 180))
        sx, sy, freq = rng.uniform(1.5, 4.0), rng.uniform(0.8, 2.0), rng.uniform(0.05, 0.15)
        k = int(6 * max(sx, sy)) | 1
        y, x = np.mgrid[-(k // 2):k // 2 + 1, -(k // 2):k // 2 + 1].astype(float)
        xr = x * np.cos(theta) + y * np.sin(theta)
        yr = -x * np.sin(theta) + y * np.cos(theta)
        kern = np.exp(-0.5 * (xr ** 2 / sx ** 2 + yr ** 2 / sy ** 2)) * np.cos(2 * np.pi * freq * xr)
        kern /= np.abs(kern).sum() + 1e-8
        return ndimage.convolve(field, kern, mode="nearest")

    def generate_sample(self, fill_target=0.40, n_octaves=4, use_gabor=True, seed=None):
        rng = np.random.RandomState(seed)
        field = self._fbm(rng, n_octaves)
        if use_gabor and rng.random() < 0.6:
            field = self._gabor(field, rng)
        mat = (field >= np.quantile(field, 1.0 - fill_target)).astype(np.int32)
        mat[0:max(2, self.h // 12), :] = 1
        return self._drc(mat)


# ============================================================
# 6. UNIFIED BATCH GENERATOR
# ============================================================
class TopologyDatasetGenerator:
    STRATEGIES = ["csg", "growth_rw", "growth_dla", "mutated", "spectral"]

    def __init__(self, canvas: TopologyCanvas):
        self.canvas = canvas
        self.csg = CSGPrimitiveGenerator(canvas)
        self.growth = GroundRootedGrowthGenerator(canvas)
        self.mutated = MutatedSeedGenerator(canvas)
        self.spectral = SpectralNoiseGenerator(canvas)

    def _make(self, strat, rng):
        s = int(rng.randint(0, 1_000_000))
        if strat == "csg":
            return self.csg.generate_sample(seed=s)
        if strat == "growth_rw":
            return self.growth.generate_sample("random_walk", n_seeds=rng.randint(2, 6),
                                               branch_prob=rng.uniform(0.01, 0.06),
                                               trace_w=int(rng.choice([3, 4])), seed=s)
        if strat == "growth_dla":
            return self.growth.generate_sample("dla", n_particles=int(rng.randint(40, 160)),
                                               trace_w=int(rng.choice([3, 4])), seed=s)
        if strat == "mutated":
            return self.mutated.generate_sample(seed=s)
        return self.spectral.generate_sample(fill_target=rng.uniform(0.30, 0.55),
                                             n_octaves=int(rng.choice([3, 4, 5])), seed=s)

    def _valid(self, topo):
        """Reject ground-only, near-empty and blob-like (overfilled) samples."""
        full = np.where(topo.all(axis=1))[0]
        gnd = (full.max() + 1) if len(full) else 0       # solid ground rows
        above = topo[gnd:, :]
        return above.size > 0 and above.sum() >= 0.02 * above.size and 0.08 <= topo.mean() <= 0.70

    def generate_batch(self, n_total=32, seed=42, symmetric=False, max_tries=20):
        """Returns (batch [N,H,W] int32, labels list[str]). Strategies are balanced;
        trivial and duplicate samples are rejected. symmetric=True mirrors L->R."""
        rng = np.random.RandomState(seed)
        samples, labels, seen = [], [], set()
        for i in range(n_total):
            strat = self.STRATEGIES[i % len(self.STRATEGIES)]
            for _ in range(max_tries):
                topo = self._make(strat, rng)
                if symmetric:
                    half = topo[:, : topo.shape[1] // 2]
                    topo = MorphologicalDRC.enforce(
                        np.concatenate([half, half[:, ::-1]], axis=1),
                        mfs_px=self.canvas.cfg.mfs_px)
                key = topo.tobytes()
                if self._valid(topo) and key not in seen:
                    seen.add(key)
                    break
            samples.append(topo)
            labels.append(strat)
        return np.array(samples, dtype=np.int32), labels

    @staticmethod
    def save(path, batch, labels):
        np.savez_compressed(path, topologies=batch.astype(np.uint8), strategies=np.array(labels))


# ============================================================
# 7. DEMO
# ============================================================
def run_stage1_demo(out="topology_stage1_v3_preview.png", n=20):
    canvas = TopologyCanvas()
    cfg = canvas.cfg
    print("=" * 65)
    print("  STAGE 1 v3: TOPOLOGY CANVAS & MULTI-STRATEGY GENERATION")
    print("=" * 65)
    print(f"  Canvas {cfg.width_mm}x{cfg.height_mm} mm | grid {cfg.grid_w}x{cfg.grid_h} | "
          f"{cfg.pitch_x:.4f} mm/px | MFS {cfg.mfs_px}px = {cfg.mfs_mm:.3f} mm\n")

    gen = TopologyDatasetGenerator(canvas)
    batch, labels = gen.generate_batch(n_total=n, seed=2026)
    TopologyDatasetGenerator.save("topologies_stage1.npz", batch, labels)

    for i, (t, s) in enumerate(zip(batch, labels)):
        st = MorphologicalDRC.report(t, cfg)
        n_rect = len(TopologyCanvas.merge_rectangles(t))
        print(f"  #{i + 1:2d} [{s:10s}] fill={st['fill_pct']:5.1f}%  cu_comp={st['n_copper_components']}  "
              f"thin_cu={st['thin_copper_px']}  thin_slot={st['thin_slot_px']}  cad_rects={n_rect}")

    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 5 * rows))
    for ax, t, s in zip(axes.flat, batch, labels):
        ax.imshow(t, cmap="copper", origin="lower",
                  extent=[canvas.ox, canvas.ox + canvas.w_mm, canvas.oy, canvas.oy + canvas.h_mm])
        ax.set_title(f"{s} ({t.mean() * 100:.0f}%)", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  Saved -> '{out}', 'topologies_stage1.npz'")


if __name__ == "__main__":
    run_stage1_demo()