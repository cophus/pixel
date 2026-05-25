"""tree_gen_01.py - procedural 2D pixel-art tree generator (v2).

Bud-based developmental growth (Stava et al. 2014, simplified to 2D, forward-only).
Each tree is fully determined by (species, seed, growth_steps).

Two sprites per tree:
    trunk_sprite   - trunk + branches + roots (collision layer)
    leaves_sprite  - foliage (decoration layer)

Palette: two base colors per species (color_bark, color_leaves); shadow and
highlight tones are derived automatically.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------- data structures ----------

@dataclass
class Internode:
    start: np.ndarray
    end: np.ndarray
    depth: int
    children: list = field(default_factory=list)
    thickness: float = 1.0
    z_front: bool = False           # render order: True = in front of trunk, False = behind

    @property
    def is_terminal(self) -> bool:
        return len(self.children) == 0


@dataclass
class _Bud:
    pos: np.ndarray
    direction: np.ndarray
    depth: int
    age: int
    is_apical: bool
    host: "Internode | None"
    chain_length: int = 0           # apicals consumed in this branch chain so far
    z_front: bool = False           # propagates to internodes and to descendant buds
    alive: bool = True


# ---------- species parameters ----------

@dataclass
class SpeciesParams:
    # internode geometry
    base_internode_length: float = 9.0
    length_age_decay: float = 0.95            # multiplied each growth step
    length_depth_decay: float = 0.85          # multiplied per branch depth
    apical_angle_var_deg: float = 4.0

    # branching
    branching_angle_mean_deg: float = 45.0
    branching_angle_var_deg: float = 8.0
    num_lateral_buds: int = 2
    max_depth: int = 3
    max_branch_chain_length: int = 4          # cap on apical-chain length for branches (depth>0)
    min_branch_height_world: float = 18.0     # no laterals below this world y

    # tropisms (additive y-bias on shoot direction, applied each step)
    trunk_gravitropism: float = 0.1           # +up: restoring force on trunk apical
    branch_gravitropism: float = 0.0          # branch apical: -=droop, +=curl up

    # bud fate
    apical_death_rate: float = 0.0         # trunk and branch apicals never randomly die
    lateral_death_rate: float = 0.02
    apical_flush_prob: float = 0.98
    lateral_flush_prob: float = 0.5
    apical_dominance: float = 0.6
    max_lateral_bud_age: int = 2

    # thickness: t = terminal + alpha * sqrt(descendants - 1), clamped to cap.
    # naturally narrows toward the tip (fewer descendants) and widens with growth_steps.
    # branch_thickness_factor multiplies the thickness of any depth > 0 internode
    # (trunk is unaffected) — gives a sharper "thin branches off thick trunk" silhouette.
    terminal_thickness: float = 0.5
    thickness_alpha: float = 0.30
    thickness_cap: float = 6.0
    branch_thickness_factor: float = 0.7
    pixels_per_unit: float = 1.8

    # palette - just two base colors; shadow / highlight / mid-light derived
    color_bark: tuple = (84, 53, 30)
    color_leaves: tuple = (76, 132, 60)

    # foliage
    leaf_shape: str = "blob"                  # 'blob' | 'needle' | 'frond'
    leaf_radius: float = 6.0
    leaf_cluster_count: int = 5
    leaves_along_branches: bool = False       # also draw foliage at non-terminal internodes
    # Foliage floor = frac × (max world y of any internode). Scales with tree height
    # so lower leaves/needles clear out automatically as the tree grows.
    foliage_min_height_frac: float = 0.0

    # roots
    root_count: int = 4
    root_height_world: float = 3.5
    root_spread_world: float = 4.0

    # ground floor: branches that would extend below this world y are clipped
    floor_y_world: float = 0.0


def species_oak() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=10.0,
        length_age_decay=0.94,
        length_depth_decay=0.6,               # branches noticeably shorter than trunk segments
        apical_angle_var_deg=3.0,
        branching_angle_mean_deg=42.0,
        branching_angle_var_deg=18.0,
        num_lateral_buds=2,
        max_depth=3,
        max_branch_chain_length=14,
        min_branch_height_world=14.0,
        trunk_gravitropism=0.12,
        branch_gravitropism=0.05,
        apical_dominance=0.5,
        lateral_flush_prob=0.35,              # more density earlier
        max_lateral_bud_age=1,
        terminal_thickness=0.5,
        thickness_alpha=0.25,
        thickness_cap=6.0,
        color_bark=(84, 53, 30),
        color_leaves=(76, 132, 60),
        leaf_shape="blob",
        leaf_radius=3.5,
        leaf_cluster_count=10,
        root_count=4,
        root_spread_world=5.0,
    )


def species_pine() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=11.0,
        length_age_decay=0.93,
        length_depth_decay=0.45,              # short horizontal branches
        apical_angle_var_deg=3.0,
        branching_angle_mean_deg=72.0,
        branching_angle_var_deg=20.0,
        num_lateral_buds=3,
        max_depth=2,
        max_branch_chain_length=10,           # shorter than v4 (was 14)
        min_branch_height_world=14.0,
        trunk_gravitropism=0.15,
        branch_gravitropism=-0.04,
        apical_dominance=0.4,
        lateral_flush_prob=0.35,
        max_lateral_bud_age=1,
        terminal_thickness=0.4,
        thickness_alpha=0.14,
        thickness_cap=5.0,
        color_bark=(70, 46, 30),
        color_leaves=(58, 108, 62),
        leaf_shape="needle",
        leaf_radius=3.0,
        leaf_cluster_count=14,
        leaves_along_branches=True,
        foliage_min_height_frac=0.35,         # bare lower trunk (branches still leafy)
        root_count=4,
        root_height_world=3.5,
        root_spread_world=4.0,
    )


def species_willow() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=8.0,
        length_age_decay=0.93,
        length_depth_decay=0.65,
        apical_angle_var_deg=6.0,
        branching_angle_mean_deg=65.0,
        branching_angle_var_deg=25.0,
        num_lateral_buds=3,
        max_depth=2,
        max_branch_chain_length=11,
        min_branch_height_world=10.0,
        trunk_gravitropism=0.18,
        branch_gravitropism=-0.15,            # noticeably more droop
        apical_dominance=0.4,
        lateral_flush_prob=0.36,
        max_lateral_bud_age=1,
        terminal_thickness=0.5,
        thickness_alpha=0.11,
        thickness_cap=4.5,
        color_bark=(90, 60, 38),
        color_leaves=(118, 156, 68),
        leaf_shape="frond",
        leaf_radius=3.0,
        leaf_cluster_count=6,
        leaves_along_branches=True,
        root_count=4,
        root_spread_world=4.5,
    )


def species_cypress() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=8.0,
        length_age_decay=0.96,
        length_depth_decay=0.55,
        apical_angle_var_deg=2.0,
        branching_angle_mean_deg=32.0,
        branching_angle_var_deg=10.0,
        num_lateral_buds=3,
        max_depth=2,
        max_branch_chain_length=10,
        min_branch_height_world=0.0,
        trunk_gravitropism=0.15,
        branch_gravitropism=0.18,
        apical_dominance=0.55,                # +0.05
        lateral_flush_prob=0.21,              # ~75% of previous 0.28
        max_lateral_bud_age=1,
        terminal_thickness=0.45,
        thickness_alpha=0.10,
        thickness_cap=4.0,
        color_bark=(68, 48, 34),
        color_leaves=(60, 100, 55),
        leaf_shape="blob",
        leaf_radius=2.5,
        leaf_cluster_count=4,                 # was 5
        leaves_along_branches=True,
        foliage_min_height_frac=0.30,         # bare lower trunk; branches still leafy
        root_count=4,
        root_height_world=3.0,
        root_spread_world=3.5,
    )


SPECIES = {
    "oak": species_oak,
    "pine": species_pine,
    "willow": species_willow,
    "cypress": species_cypress,
}


def _derived_palette(params: SpeciesParams) -> dict:
    """Compute shadow / mid / highlight tones from the two base colors.

    bark:           3 tones — shadow (×0.5), base, highlight (50% bark + 50% white)
    leaves:         4 tones — shadow (×0.5), base, mid (75% leaf + 25% white),
                              highlight (45% leaf + 55% white)
    """
    bark = params.color_bark
    leaves = params.color_leaves
    return {
        "bark_shadow":    tuple(int(c * 0.5) for c in bark),
        "bark_highlight": tuple(min(int(0.5 * c + 0.5 * 255), 255) for c in bark),
        "leaf_shadow":    tuple(int(c * 0.5) for c in leaves),
        "leaf_mid":       tuple(min(int(0.75 * c + 0.25 * 255), 255) for c in leaves),
        "leaf_highlight": tuple(min(int(0.45 * c + 0.55 * 255), 255) for c in leaves),
    }


# ---------- growth simulation ----------

def _rotate(v: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def grow(seed: int, growth_steps: int, params: SpeciesParams) -> list[Internode]:
    rng = np.random.default_rng(seed)

    root = _Bud(
        pos=np.array([0.0, 0.0]),
        direction=np.array([0.0, 1.0]),
        depth=0, age=0,
        is_apical=True, host=None,
        chain_length=0,
        z_front=False,
    )
    buds: list[_Bud] = [root]
    internodes: list[Internode] = []

    for step in range(growth_steps):
        new_buds: list[_Bud] = []
        for bud in buds:
            if not bud.alive:
                continue
            if bud.depth > params.max_depth:
                bud.alive = False
                continue

            # cap on branch chain length (non-trunk apicals)
            if bud.is_apical and bud.depth > 0 and bud.chain_length >= params.max_branch_chain_length:
                bud.alive = False
                continue

            # suppress laterals near ground
            if not bud.is_apical and bud.pos[1] < params.min_branch_height_world:
                bud.alive = False
                continue

            # dormant laterals retire
            if not bud.is_apical and bud.age > params.max_lateral_bud_age:
                bud.alive = False
                continue

            death_p = params.apical_death_rate if bud.is_apical else params.lateral_death_rate
            if rng.random() < death_p:
                bud.alive = False
                continue

            if bud.is_apical:
                p_flush = params.apical_flush_prob
            else:
                # apical dominance suppresses fresh laterals; eases with age
                suppression = params.apical_dominance * np.exp(-bud.age * 0.4)
                p_flush = params.lateral_flush_prob * (1.0 - suppression)

            if rng.random() > p_flush:
                continue  # dormant; retry next step

            # determine shoot direction
            shoot_dir = bud.direction.copy()
            if bud.is_apical:
                grav = params.trunk_gravitropism if bud.depth == 0 else params.branch_gravitropism
                if grav != 0.0:
                    shoot_dir = shoot_dir + np.array([0.0, grav])
                    # Inline 2D-norm: np.linalg.norm has Python-wrapper overhead disproportionate to a 2D vector.
                    _sx = float(shoot_dir[0]); _sy = float(shoot_dir[1])
                    shoot_dir = shoot_dir / ((_sx * _sx + _sy * _sy) ** 0.5 + 1e-9)
                var = np.deg2rad(params.apical_angle_var_deg)
            else:
                var = np.deg2rad(params.branching_angle_var_deg * 0.3)
            shoot_dir = _rotate(shoot_dir, rng.normal(0.0, var))

            length = (
                params.base_internode_length
                * (params.length_age_decay ** step)
                * (params.length_depth_decay ** bud.depth)
            )
            end_pos = bud.pos + shoot_dir * length

            # Ground-floor clip: branches stop growing once they hit (or would cross) the floor.
            if end_pos[1] < params.floor_y_world:
                bud.alive = False
                continue

            ino = Internode(start=bud.pos.copy(), end=end_pos, depth=bud.depth,
                            z_front=bud.z_front)
            if bud.host is not None:
                bud.host.children.append(ino)
            internodes.append(ino)

            new_chain = (bud.chain_length + 1) if bud.is_apical else 1
            new_buds.append(_Bud(
                pos=end_pos.copy(), direction=shoot_dir.copy(),
                depth=bud.depth, age=0,
                is_apical=True, host=ino,
                chain_length=new_chain,
                z_front=bud.z_front,          # apical inherits z-group
            ))

            # Alternating left/right at each node, with parity flipped on adjacent
            # internodes so coverage is more uniform up the trunk/branch.
            parity = (bud.chain_length + 1) % 2  # the new internode's chain index
            for k in range(params.num_lateral_buds):
                sign = -1.0 if (k + parity) % 2 == 0 else 1.0
                if rng.random() < 0.1:           # occasional flip for variety
                    sign = -sign
                mean = np.deg2rad(params.branching_angle_mean_deg)
                jit = np.deg2rad(params.branching_angle_var_deg)
                lateral_dir = _rotate(shoot_dir, sign * (mean + rng.normal(0.0, jit)))
                # First-order branches off the trunk (depth -> 1) get a random
                # z-group; sub-branches inherit their parent's z-group so a branch's
                # whole subtree stays consistent.
                if bud.depth == 0:
                    lateral_z = bool(rng.random() < 0.5)
                else:
                    lateral_z = bud.z_front
                new_buds.append(_Bud(
                    pos=end_pos.copy(), direction=lateral_dir,
                    depth=bud.depth + 1, age=0,
                    is_apical=False, host=ino,
                    chain_length=0,
                    z_front=lateral_z,
                ))

            bud.alive = False  # consumed

        for b in buds:
            if b.alive:
                b.age += 1
        buds.extend(new_buds)

    _propagate_thickness(internodes, params)
    return internodes


def _propagate_thickness(internodes: list[Internode], params: SpeciesParams) -> None:
    """Thickness based on subtree size (descendants).

        thickness = terminal + alpha * sqrt(descendants - 1)   (clamped to cap)

    The trunk near the base has all descendants flowing through it, so it is the
    thickest. Going up the trunk, fewer descendants remain -> thinner. Branches
    inherit the same rule on their own subtree, so they widen with age too.
    """
    if not internodes:
        return
    # Children are appended after parents in the growth loop, so iterating
    # in reverse order processes leaves before their parents.
    desc: dict = {}
    for ino in reversed(internodes):
        n = 1
        for c in ino.children:
            n += desc.get(id(c), 1)
        desc[id(ino)] = n
    alpha = params.thickness_alpha
    cap = params.thickness_cap
    term = params.terminal_thickness
    bf = params.branch_thickness_factor
    for ino in internodes:
        n = desc[id(ino)]
        t = term + alpha * float(np.sqrt(max(n - 1, 0)))
        if ino.depth > 0:
            t = max(t * bf, term)       # branches are thinner; clamp at terminal so twigs stay visible
        ino.thickness = min(t, cap)


# ---------- rasterization ----------

def _world_to_canvas(pts: np.ndarray, size: int, params: SpeciesParams) -> np.ndarray:
    s = params.pixels_per_unit
    margin = 8
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = size * 0.5 + pts[:, 0] * s
    out[:, 1] = (size - margin) - pts[:, 1] * s
    return out


# --- mask caches ---
# Profiling showed >50% of render time was np.ogrid + comparison inside per-stamp
# disk/ellipse mask construction. Caching the full mask once per radius pair
# converts the per-stamp work to a simple slice + indexed assignment.
# We also cache uint16 versions for the leaf-count map: a contiguous `count_map[slice]
# += mask_u16` is much faster than the fancy-boolean-indexed `count_map[slice][bool]
# += 1`.
_DISK_MASKS: dict[int, np.ndarray] = {}
_DISK_MASKS_U16: dict[int, np.ndarray] = {}
_ELLIPSE_MASKS: dict[tuple[int, int], np.ndarray] = {}
_ELLIPSE_MASKS_U16: dict[tuple[int, int], np.ndarray] = {}


def _disk_mask(r: int) -> np.ndarray:
    m = _DISK_MASKS.get(r)
    if m is None:
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        m = (xx * xx + yy * yy) <= r * r + 0.3
        _DISK_MASKS[r] = m
        _DISK_MASKS_U16[r] = m.astype(np.uint16)
    return m


def _disk_mask_u16(r: int) -> np.ndarray:
    if r not in _DISK_MASKS_U16:
        _disk_mask(r)
    return _DISK_MASKS_U16[r]


def _ellipse_mask(rx: int, ry: int) -> np.ndarray:
    key = (rx, ry)
    m = _ELLIPSE_MASKS.get(key)
    if m is None:
        r = max(rx, ry)
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        m = ((xx.astype(np.float32) / rx) ** 2 + (yy.astype(np.float32) / ry) ** 2) <= 1.05
        _ELLIPSE_MASKS[key] = m
        _ELLIPSE_MASKS_U16[key] = m.astype(np.uint16)
    return m


def _ellipse_mask_u16(rx: int, ry: int) -> np.ndarray:
    key = (rx, ry)
    if key not in _ELLIPSE_MASKS_U16:
        _ellipse_mask(rx, ry)
    return _ELLIPSE_MASKS_U16[key]


def _stamp_disk(img: np.ndarray, cx: int, cy: int, r: int, color,
                count_map: np.ndarray | None = None) -> None:
    """Optional count_map: same shape as img (H, W); incremented by 1 wherever the
    stamp paints. Used to track per-pixel leaf-stamp count for multiplicative opacity."""
    if r <= 0:
        if 0 <= cx < img.shape[1] and 0 <= cy < img.shape[0]:
            img[cy, cx] = color
            if count_map is not None:
                count_map[cy, cx] += 1
        return
    mask = _disk_mask(r)
    h, w = img.shape[:2]
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    mx0 = x0 - (cx - r)
    my0 = y0 - (cy - r)
    sub = mask[my0:my0 + (y1 - y0), mx0:mx0 + (x1 - x0)]
    img[y0:y1, x0:x1][sub] = color
    if count_map is not None:
        # Contiguous slice-add with precomputed uint16 mask is much faster than
        # fancy-boolean-indexed `[sub] += 1` because it avoids building the index.
        u16 = _disk_mask_u16(r)
        count_map[y0:y1, x0:x1] += u16[my0:my0 + (y1 - y0), mx0:mx0 + (x1 - x0)]


def _stamp_ellipse(img: np.ndarray, cx: int, cy: int, rx: int, ry: int, color,
                   count_map: np.ndarray | None = None) -> None:
    if rx <= 0 or ry <= 0:
        return
    mask = _ellipse_mask(rx, ry)
    r = max(rx, ry)
    h, w = img.shape[:2]
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    mx0 = x0 - (cx - r)
    my0 = y0 - (cy - r)
    sub = mask[my0:my0 + (y1 - y0), mx0:mx0 + (x1 - x0)]
    img[y0:y1, x0:x1][sub] = color
    if count_map is not None:
        u16 = _ellipse_mask_u16(rx, ry)
        count_map[y0:y1, x0:x1] += u16[my0:my0 + (y1 - y0), mx0:mx0 + (x1 - x0)]


def _draw_segment(img: np.ndarray, p0, p1, thickness: float, color) -> None:
    """Vectorized: rasterize a thick line as a single distance-to-segment numpy op."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    L2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
    if L2 < 1e-12:
        return
    r = max(int(round(thickness * 0.5)), 0)
    if r == 0:
        _paint_pixel_line(img, p0, p1, color)
        return
    h, w = img.shape[:2]
    xmin = max(int(min(x0, x1)) - r, 0)
    xmax = min(int(max(x0, x1)) + r + 1, w)
    ymin = max(int(min(y0, y1)) - r, 0)
    ymax = min(int(max(y0, y1)) + r + 1, h)
    if xmin >= xmax or ymin >= ymax:
        return
    xs = np.arange(xmin, xmax, dtype=np.float32)
    ys = np.arange(ymin, ymax, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    dx = x1 - x0
    dy = y1 - y0
    t = ((xx - x0) * dx + (yy - y0) * dy) / L2
    np.clip(t, 0.0, 1.0, out=t)
    px = x0 + t * dx
    py = y0 + t * dy
    d2 = (xx - px) ** 2 + (yy - py) ** 2
    mask = d2 <= r * r + 0.3
    img[ymin:ymax, xmin:xmax][mask] = color


def _paint_pixel_line(img: np.ndarray, p0, p1, color,
                      count_map: np.ndarray | None = None) -> None:
    # Hot loop: ~700k calls in a busy pine render. Optimized to use:
    #  - bare-arithmetic length (avoids np.hypot Python wrapper)
    #  - `int(v + 0.5)` instead of `int(round(v))` (a few hundred ns/iter saved;
    #    negative values truncate toward 0 but they're clipped by the bounds check)
    x0 = float(p0[0]); y0 = float(p0[1])
    dx = float(p1[0]) - x0
    dy = float(p1[1]) - y0
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return
    n = int(L2 ** 0.5 * 2.0)
    if n < 2:
        n = 2
    inv_n = 1.0 / n
    h, w = img.shape[:2]
    for i in range(n + 1):
        t = i * inv_n
        x = int(x0 + t * dx + 0.5)
        y = int(y0 + t * dy + 0.5)
        if 0 <= x < w and 0 <= y < h:
            img[y, x] = color
            if count_map is not None:
                count_map[y, x] += 1


def _draw_bark_segment(img: np.ndarray, p0, p1, thickness: float,
                       base, shadow, highlight) -> None:
    """3-tone bark: base body + 1px highlight on upper-left edge + 1px shadow on lower-right."""
    _draw_segment(img, p0, p1, thickness, base)
    if thickness < 2.5:
        return
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(np.hypot(dx, dy), 1e-6)
    nx, ny = -dy / L, dx / L
    # n points toward upper-left (light); -n points lower-right (shadow).
    if nx + ny > 0:
        nx, ny = -nx, -ny
    off = (thickness - 1.0) * 0.5
    hi0 = (p0[0] + nx * off, p0[1] + ny * off)
    hi1 = (p1[0] + nx * off, p1[1] + ny * off)
    sh0 = (p0[0] - nx * off, p0[1] - ny * off)
    sh1 = (p1[0] - nx * off, p1[1] - ny * off)
    _paint_pixel_line(img, hi0, hi1, highlight)
    _paint_pixel_line(img, sh0, sh1, shadow)


def _draw_roots(img: np.ndarray, base_x: float, base_y: float,
                params: SpeciesParams, rng: np.random.Generator,
                trunk_thickness: float) -> None:
    """Roots that fan out from the trunk base AT GROUND LEVEL (so the trunk doesn't
    appear to extend below where the roots attach). Thickness is a fraction of the
    trunk thickness so they look like proper buttress flares on mature trees."""
    n = params.root_count
    if n <= 0:
        return
    # Visibility ramp: 0 below trunk thickness 1.0, 1.0 at thickness 3.0, capped at 1.5.
    visibility = (trunk_thickness - 1.0) / 2.0
    if visibility <= 0.0:
        return
    visibility = min(visibility, 1.5)
    s = params.pixels_per_unit
    trunk_px = trunk_thickness * s
    half_w = trunk_px * 0.5
    spread_px = params.root_spread_world * s * visibility
    pal = _derived_palette(params)

    for i in range(n):
        side = -1.0 if i < n / 2 else 1.0
        # Attach at the trunk base, spread across the trunk's width
        attach_off = rng.uniform(0.25, 0.95) * half_w
        ax = base_x + side * attach_off
        ay = base_y - rng.uniform(0.0, 1.5)       # essentially at ground (tiny upward jitter)
        # Tip: out from the trunk and slightly into the ground
        bx = base_x + side * (half_w + rng.uniform(0.7, 1.3) * spread_px)
        by = base_y + rng.uniform(1.0, 3.0)
        # Thicker base: ~40% of trunk thickness instead of ~25%
        base_thick = max(trunk_px * 0.42 * rng.uniform(0.85, 1.15), 3.0)

        prev = (ax, ay)
        n_seg = 6
        for k in range(1, n_seg + 1):
            t = k / n_seg
            cx = ax + (bx - ax) * t
            cy = ay + (by - ay) * t
            seg_thick = max(base_thick * (1.0 - t) ** 1.3 + 0.8, 1.0)
            _draw_bark_segment(img, prev, (cx, cy), seg_thick,
                               params.color_bark, pal["bark_shadow"], pal["bark_highlight"])
            prev = (cx, cy)


def _paint_foliage(img: np.ndarray, center, params: SpeciesParams,
                   rng: np.random.Generator, pal: dict,
                   count_map: np.ndarray | None = None) -> None:
    """Paint one foliage cluster-group at a canvas point.

    Simplified from earlier versions to ~3-5 stamps per cluster (was 5-7); biggest
    visual element is the main blob, so we keep its lumpy 2-stamp form and drop
    redundant sub-strokes. RNG values are pre-batched per cluster-group to cut
    per-call Python overhead.
    """
    shape = params.leaf_shape
    r = params.leaf_radius
    n = params.leaf_cluster_count
    cx, cy = float(center[0]), float(center[1])

    leaf_shadow = pal["leaf_shadow"]
    leaf_mid = pal["leaf_mid"]
    leaf_highlight = pal["leaf_highlight"]

    if shape == "needle":
        scatters = rng.normal(0.0, r * 0.4, size=(n, 2))
        lengths = rng.uniform(2.0, 4.5, size=n)
        angles = rng.uniform(np.pi * 0.3, np.pi * 0.7, size=n)
        flips = rng.random(size=n) < 0.5
        colors_roll = rng.random(size=n)
        for i in range(n):
            bx = cx + scatters[i, 0]
            by = cy + scatters[i, 1]
            ang = (np.pi - angles[i]) if flips[i] else angles[i]
            ex = bx + np.cos(ang) * lengths[i]
            ey = by + np.sin(ang) * lengths[i]
            roll = colors_roll[i]
            color = leaf_shadow if roll < 0.25 else (leaf_mid if roll > 0.85 else params.color_leaves)
            _paint_pixel_line(img, (bx, by), (ex, ey), color, count_map=count_map)
        # bright highlights at upper-left
        n_hi = max(n // 4, 1)
        hx = (cx + rng.normal(0, r * 0.25, size=n_hi)).round().astype(int)
        hy = (cy - r * 0.35 + rng.normal(0, r * 0.2, size=n_hi)).round().astype(int)
        h, w = img.shape[:2]
        for i in range(n_hi):
            x = int(hx[i]); y = int(hy[i])
            if 0 <= x < w and 0 <= y < h:
                img[y, x] = leaf_highlight
                if count_map is not None:
                    count_map[y, x] += 1
        return

    if shape == "frond":
        # 3 stamps per cluster: shadow ellipse, main ellipse, highlight dot.
        off_xs = rng.normal(0.0, r * 0.55, size=n)
        off_ys = rng.uniform(0.2, 1.0, size=n) * r
        rxs = np.maximum((r * rng.uniform(0.25, 0.45, size=n)).round().astype(int), 1)
        rys = np.maximum((r * rng.uniform(0.9, 1.5, size=n)).round().astype(int), 2)
        for i in range(n):
            ex = int(round(cx + off_xs[i]))
            ey = int(round(cy + off_ys[i]))
            rx = int(rxs[i]); ry = int(rys[i])
            _stamp_ellipse(img, ex, ey + 1, rx, ry, leaf_shadow, count_map=count_map)
            _stamp_ellipse(img, ex, ey, rx, ry, params.color_leaves, count_map=count_map)
            _stamp_disk(img, ex - 1, ey - max(ry // 3, 1), 1, leaf_highlight, count_map=count_map)
        return

    # default 'blob' — 5 stamps per cluster (shadow + 2 main lumpy + 1 midlight + 1 highlight).
    cc_xs = cx + rng.normal(0.0, r * 0.45, size=n)
    cc_ys = cy + rng.normal(0.0, r * 0.45, size=n)
    cluster_rs = np.maximum((r * rng.uniform(0.55, 0.85, size=n)).round().astype(int), 2)
    main_offs = rng.normal(0.0, 1.0, size=(n, 2, 2))    # 2 main blobs × (dx,dy) per cluster
    for i in range(n):
        ccx = cc_xs[i]; ccy = cc_ys[i]; cr = int(cluster_rs[i])
        # shadow (slightly larger, offset down)
        _stamp_ellipse(img, int(ccx), int(ccy + max(cr // 3, 1)),
                       cr, max(int(cr * 0.85), 2), leaf_shadow, count_map=count_map)
        # 2 main overlapping disks for lumpy look
        mr = max(int(cr * 0.7), 1)
        scale = cr * 0.3
        for k in range(2):
            mox = ccx + main_offs[i, k, 0] * scale
            moy = ccy + main_offs[i, k, 1] * scale
            _stamp_disk(img, int(mox), int(moy), mr, params.color_leaves, count_map=count_map)
        # 1 mid-light disk upper-left
        lr = max(int(cr * 0.4), 1)
        _stamp_disk(img, int(ccx - cr * 0.25), int(ccy - cr * 0.25), lr, leaf_mid, count_map=count_map)
        # 1 highlight (smaller) upper-left
        hr = max(int(cr * 0.3), 1)
        _stamp_disk(img, int(ccx - cr * 0.35), int(ccy - cr * 0.35), hr, leaf_highlight, count_map=count_map)


def render(internodes: list[Internode], params: SpeciesParams,
           size: int = 256, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (trunk_rgb, leaves_rgb, leaf_count).

    leaf_count is a HxW uint16 array tracking how many leaf stamps touched each
    pixel — combine() uses it for multiplicative alpha so overlapping leaves
    accumulate opacity (1 leaf = single-layer alpha, 5 leaves = nearly opaque).
    """
    pal = _derived_palette(params)
    trunk = np.full((size, size, 3), 255, dtype=np.uint8)
    leaves = np.full((size, size, 3), 255, dtype=np.uint8)
    leaf_count = np.zeros((size, size), dtype=np.uint16)

    pts = np.array([p for ino in internodes for p in (ino.start, ino.end)]) if internodes \
        else np.zeros((0, 2))
    canvas_pts = _world_to_canvas(pts, size, params) if len(pts) else pts
    segs = canvas_pts.reshape(-1, 2, 2) if len(canvas_pts) else canvas_pts
    s = params.pixels_per_unit

    # Trunk + branches paint order:
    #   1. behind branches (z_front=False, depth>0), deepest first
    #   2. trunk (depth=0)
    #   3. front branches (z_front=True), deepest first within the group
    # Sorting key (z_front, -depth) ascending achieves this because z_front False<True
    # and -depth places deepest first within each z group.
    if internodes:
        order = sorted(range(len(internodes)),
                       key=lambda i: (internodes[i].z_front, -internodes[i].depth))
        for i in order:
            thickness_px = max(internodes[i].thickness * s, 1.0)
            _draw_bark_segment(trunk, segs[i, 0], segs[i, 1], thickness_px,
                               params.color_bark, pal["bark_shadow"], pal["bark_highlight"])

    # Roots at the base — scaled by the actual trunk thickness at the root
    base_x = size * 0.5
    base_y = size - 8
    trunk_thick = internodes[0].thickness if internodes else params.terminal_thickness
    _draw_roots(trunk, base_x, base_y, params, np.random.default_rng(seed ^ 0xCAFE), trunk_thick)

    # Foliage rules:
    #   - Terminal internodes: always paint (subject to trunk-floor check below).
    #   - Non-terminal branch internodes (depth > 0): paint iff leaves_along_branches.
    #   - Non-terminal trunk internodes (depth == 0): NEVER paint — no leaves along
    #     the trunk's length even when leaves_along_branches is True.
    #   - Trunk terminal (top of the trunk) is also gated by foliage_min_height_frac,
    #     which is a fraction of max tree height so the floor rises as the tree grows.
    if internodes:
        rng = np.random.default_rng(seed ^ 0xBEEF)
        max_y = max(ino.end[1] for ino in internodes)
        trunk_foliage_floor = max_y * params.foliage_min_height_frac
        for i, ino in enumerate(internodes):
            if ino.is_terminal:
                if ino.depth == 0 and ino.end[1] < trunk_foliage_floor:
                    continue
            else:
                if not params.leaves_along_branches:
                    continue
                if ino.depth == 0:
                    continue
            _paint_foliage(leaves, segs[i, 1], params, rng, pal, count_map=leaf_count)

    return trunk, leaves, leaf_count


_OPACITY_COUNT_SCALE = 10.0  # divides leaf_count before exponentiation. higher = softer accumulation


def combine(trunk: np.ndarray, leaves: np.ndarray, leaf_count: np.ndarray | None = None,
            opacity: float = 1.0) -> np.ndarray:
    """Composite leaves on top of trunk with multiplicative-opacity accumulation.

    If leaf_count is provided, per-pixel alpha is
        final_alpha = 1 - (1 - opacity)^(count / SCALE)
    so overlapping leaf stamps still build up opacity (denser regions stay solid as
    the slider drops), but the slider has a wide usable range — at opacity=0.5 you
    can already see real transparency through the canopy.

    SCALE roughly maps "1 slider unit" to "1 visible leaf"; a typical leaf cluster
    paints ~5-10 stamps, hence the default of 10. Tuning the value globally adjusts
    how aggressively overlap accumulates.

    Without leaf_count, falls back to a uniform whole-sprite blend.
    """
    out = trunk.copy()
    if leaf_count is not None:
        if opacity <= 0.001:
            return out
        if opacity >= 0.999:
            mask = leaf_count > 0
            out[mask] = leaves[mask]
            return out
        # Multiplicative accumulation, softened by SCALE so the slider behaves linearly.
        scaled = leaf_count.astype(np.float32) / _OPACITY_COUNT_SCALE
        final_alpha = 1.0 - np.power(1.0 - opacity, scaled, dtype=np.float32)
        alpha_3 = final_alpha[..., None]
        leaf_f = leaves.astype(np.float32)
        out_f = out.astype(np.float32)
        blended = leaf_f * alpha_3 + out_f * (1.0 - alpha_3)
        return blended.astype(np.uint8)

    # Legacy uniform-blend path (kept for callers that still pass just (trunk, leaves)).
    mask = (leaves != 255).any(axis=-1)
    if not mask.any():
        return out
    if opacity >= 0.999:
        out[mask] = leaves[mask]
    elif opacity > 0.001:
        leaf_px = leaves[mask].astype(np.float32)
        bg_px = out[mask].astype(np.float32)
        out[mask] = (opacity * leaf_px + (1.0 - opacity) * bg_px).astype(np.uint8)
    return out


# ---------- top-level handle ----------

@dataclass
class Tree:
    species: str = "oak"
    seed: int = 0
    growth_steps: int = 12
    size: int = 256

    def __post_init__(self):
        if self.species not in SPECIES:
            raise ValueError(f"unknown species: {self.species}; choices: {list(SPECIES)}")
        self.params = SPECIES[self.species]()
        self._skeleton: list[Internode] | None = None

    @property
    def skeleton(self) -> list[Internode]:
        if self._skeleton is None:
            self._skeleton = grow(self.seed, self.growth_steps, self.params)
        return self._skeleton

    def _render(self):
        if not hasattr(self, "_render_cache") or self._render_cache is None:
            self._render_cache = render(self.skeleton, self.params, size=self.size, seed=self.seed)
        return self._render_cache

    def sprites(self) -> tuple[np.ndarray, np.ndarray]:
        trunk, leaves, _ = self._render()
        return trunk, leaves

    def sprites_with_count(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._render()

    def combined(self, opacity: float = 1.0) -> np.ndarray:
        trunk, leaves, leaf_count = self._render()
        return combine(trunk, leaves, leaf_count, opacity)
