"""tree_gen_01.py - procedural 2D pixel-art tree generator (v1).

Bud-based developmental growth, inspired by Stava et al. 2014 (Inverse
Procedural Modelling of Trees) but simplified to 2D and forward-only.

Each tree is fully determined by (species, seed, growth_steps).

Two sprites per tree:
    trunk_sprite   - trunk + branches (collision layer in-game)
    leaves_sprite  - foliage clusters (decoration layer)

Default canvas is 256x256 with a white background; combine() merges the two.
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
    parent: "Internode | None" = None
    children: list = field(default_factory=list)
    thickness: float = 1.0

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
    alive: bool = True


# ---------- species parameters ----------

@dataclass
class SpeciesParams:
    # geometry
    base_internode_length: float = 11.0
    length_age_decay: float = 0.93         # multiplied each growth step (tree-age)
    length_depth_decay: float = 0.88       # multiplied per branch depth
    apical_angle_var_deg: float = 8.0
    branching_angle_mean_deg: float = 45.0
    branching_angle_var_deg: float = 10.0
    num_lateral_buds: int = 2
    max_depth: int = 5
    gravitropism: float = 0.05             # additive y-bias on shoot direction

    # bud fate
    apical_death_rate: float = 0.02
    lateral_death_rate: float = 0.04
    apical_flush_prob: float = 0.98
    lateral_flush_prob: float = 0.5
    apical_dominance: float = 0.6          # suppresses fresh laterals; eases with age
    max_lateral_bud_age: int = 2           # dormant laterals retire after this many steps

    # thickness & projection
    terminal_thickness: float = 1.6
    pixels_per_unit: float = 1.9

    # palette
    trunk_color: tuple = (84, 53, 30)
    leaf_color: tuple = (76, 132, 60)
    leaf_highlight: tuple = (140, 180, 90)
    leaf_shadow: tuple = (44, 90, 44)

    # foliage
    leaf_radius: float = 8.0
    leaf_cluster_count: int = 4


def species_oak() -> SpeciesParams:
    return SpeciesParams(
        num_lateral_buds=2,
        max_depth=3,
        apical_dominance=0.7,
        lateral_flush_prob=0.4,
        max_lateral_bud_age=2,
    )


def species_pine() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=11.0,
        length_age_decay=0.96,
        length_depth_decay=0.88,
        apical_angle_var_deg=2.0,
        branching_angle_mean_deg=85.0,
        branching_angle_var_deg=5.0,
        num_lateral_buds=3,
        max_depth=2,
        gravitropism=0.0,                  # let branches stay horizontal
        apical_dominance=0.5,              # let laterals fire more readily
        lateral_flush_prob=0.55,
        max_lateral_bud_age=1,
        terminal_thickness=1.7,
        trunk_color=(72, 48, 30),
        leaf_color=(56, 110, 60),
        leaf_highlight=(98, 152, 80),
        leaf_shadow=(36, 76, 44),
        leaf_radius=8.5,
        leaf_cluster_count=4,
    )


def species_willow() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=11.0,
        length_age_decay=0.95,
        length_depth_decay=0.95,           # branches nearly as long as trunk
        apical_angle_var_deg=5.0,
        branching_angle_mean_deg=45.0,
        branching_angle_var_deg=15.0,
        num_lateral_buds=2,
        max_depth=2,                       # trunk + drooping branches only
        gravitropism=-0.55,                # strong droop
        apical_dominance=0.5,
        lateral_flush_prob=0.55,
        max_lateral_bud_age=2,
        terminal_thickness=1.5,
        trunk_color=(92, 62, 38),
        leaf_color=(120, 158, 70),
        leaf_highlight=(170, 200, 95),
        leaf_shadow=(80, 116, 50),
        leaf_radius=7.0,
        leaf_cluster_count=5,
    )


def species_cypress() -> SpeciesParams:
    return SpeciesParams(
        base_internode_length=10.0,
        length_age_decay=0.96,
        length_depth_decay=0.95,
        apical_angle_var_deg=2.0,
        branching_angle_mean_deg=12.0,     # nearly vertical
        branching_angle_var_deg=4.0,
        num_lateral_buds=3,                # bushy column
        max_depth=2,
        gravitropism=0.3,                  # strongly upward
        apical_dominance=0.4,
        apical_flush_prob=0.99,
        lateral_flush_prob=0.55,
        max_lateral_bud_age=1,
        terminal_thickness=1.4,
        trunk_color=(70, 50, 36),
        leaf_color=(60, 100, 55),
        leaf_highlight=(110, 150, 80),
        leaf_shadow=(40, 75, 45),
        leaf_radius=7.5,
        leaf_cluster_count=5,
    )


SPECIES = {
    "oak": species_oak,
    "pine": species_pine,
    "willow": species_willow,
    "cypress": species_cypress,
}


# ---------- growth simulation ----------

def _rotate(v: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def grow(seed: int, growth_steps: int, params: SpeciesParams) -> list[Internode]:
    """Run the developmental loop; return the list of generated internodes."""
    rng = np.random.default_rng(seed)

    root = _Bud(
        pos=np.array([0.0, 0.0]),
        direction=np.array([0.0, 1.0]),
        depth=0, age=0,
        is_apical=True, host=None,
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

            if not bud.is_apical and bud.age > params.max_lateral_bud_age:
                bud.alive = False  # dormant laterals retire
                continue

            death_p = params.apical_death_rate if bud.is_apical else params.lateral_death_rate
            if rng.random() < death_p:
                bud.alive = False
                continue

            if bud.is_apical:
                p_flush = params.apical_flush_prob
            else:
                # Apical dominance suppresses fresh laterals; decays with bud age.
                suppression = params.apical_dominance * np.exp(-bud.age * 0.4)
                p_flush = params.lateral_flush_prob * (1.0 - suppression)

            if rng.random() > p_flush:
                continue  # dormant - retry next step

            if bud.is_apical:
                var = np.deg2rad(params.apical_angle_var_deg)
            else:
                var = np.deg2rad(params.branching_angle_var_deg * 0.3)
            shoot_dir = _rotate(bud.direction, rng.normal(0.0, var))

            if params.gravitropism != 0.0:
                shoot_dir = shoot_dir + np.array([0.0, params.gravitropism])
                shoot_dir = shoot_dir / (np.linalg.norm(shoot_dir) + 1e-9)

            length = (
                params.base_internode_length
                * (params.length_age_decay ** step)
                * (params.length_depth_decay ** bud.depth)
            )
            end_pos = bud.pos + shoot_dir * length

            ino = Internode(start=bud.pos.copy(), end=end_pos, depth=bud.depth, parent=bud.host)
            if bud.host is not None:
                bud.host.children.append(ino)
            internodes.append(ino)

            new_buds.append(_Bud(
                pos=end_pos.copy(), direction=shoot_dir.copy(),
                depth=bud.depth, age=0,
                is_apical=True, host=ino,
            ))

            for _ in range(params.num_lateral_buds):
                sign = 1.0 if rng.random() < 0.5 else -1.0
                mean = np.deg2rad(params.branching_angle_mean_deg)
                jit = np.deg2rad(params.branching_angle_var_deg)
                lateral_dir = _rotate(shoot_dir, sign * (mean + rng.normal(0.0, jit)))
                new_buds.append(_Bud(
                    pos=end_pos.copy(), direction=lateral_dir,
                    depth=bud.depth + 1, age=0,
                    is_apical=False, host=ino,
                ))

            bud.alive = False  # consumed

        for b in buds:
            if b.alive:
                b.age += 1
        buds.extend(new_buds)

    _propagate_thickness(internodes, params.terminal_thickness)
    return internodes


def _propagate_thickness(internodes: list[Internode], terminal: float) -> None:
    """Pipe model: parent_thickness^2 = sum(children_thickness^2). Process deepest first."""
    for ino in sorted(internodes, key=lambda x: -x.depth):
        if ino.is_terminal:
            ino.thickness = terminal
        else:
            ino.thickness = float(np.sqrt(sum(c.thickness ** 2 for c in ino.children)))


# ---------- rasterization ----------

def _world_to_canvas(pts: np.ndarray, size: int, params: SpeciesParams) -> np.ndarray:
    """Map world (+y up, origin at root base) to canvas (+y down, base at bottom-center)."""
    s = params.pixels_per_unit
    margin = 6
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = size * 0.5 + pts[:, 0] * s
    out[:, 1] = (size - margin) - pts[:, 1] * s
    return out


def _stamp_disk(img: np.ndarray, cx: int, cy: int, r: int, color) -> None:
    if r <= 0:
        if 0 <= cx < img.shape[1] and 0 <= cy < img.shape[0]:
            img[cy, cx] = color
        return
    h, w = img.shape[:2]
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0 - cy : y1 - cy, x0 - cx : x1 - cx]
    mask = xx * xx + yy * yy <= r * r + 0.3
    img[y0:y1, x0:x1][mask] = color


def _draw_segment(img: np.ndarray, p0, p1, thickness: float, color) -> None:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 1e-6:
        return
    n = max(int(length * 2.0), 2)
    r = max(int(round(thickness * 0.5)), 0)
    for i in range(n + 1):
        t = i / n
        _stamp_disk(img, int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0))), r, color)


def render(internodes: list[Internode], params: SpeciesParams,
           size: int = 256, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (trunk_sprite, leaves_sprite); white background, uint8 RGB."""
    trunk = np.full((size, size, 3), 255, dtype=np.uint8)
    leaves = np.full((size, size, 3), 255, dtype=np.uint8)
    if not internodes:
        return trunk, leaves

    pts = np.array([p for ino in internodes for p in (ino.start, ino.end)])
    canvas_pts = _world_to_canvas(pts, size, params)
    segs = canvas_pts.reshape(-1, 2, 2)
    s = params.pixels_per_unit

    # Deepest (thinnest) first so trunk paints last and stays on top at joints.
    order = sorted(range(len(internodes)), key=lambda i: -internodes[i].depth)
    for i in order:
        thickness_px = max(internodes[i].thickness * s, 1.0)
        _draw_segment(trunk, segs[i, 0], segs[i, 1], thickness_px, params.trunk_color)

    rng = np.random.default_rng(seed ^ 0xBEEF)
    leaf_r = params.leaf_radius
    for i, ino in enumerate(internodes):
        if not ino.is_terminal:
            continue
        end = segs[i, 1]
        for _ in range(params.leaf_cluster_count):
            off = rng.normal(0.0, leaf_r * 0.55, size=2)
            r = max(int(round(leaf_r * rng.uniform(0.75, 1.15))), 2)
            cx, cy = int(round(end[0] + off[0])), int(round(end[1] + off[1]))
            _stamp_disk(leaves, cx, cy + max(r // 3, 1), r, params.leaf_shadow)
            _stamp_disk(leaves, cx, cy, r, params.leaf_color)
            hr = max(int(round(r * 0.45)), 1)
            _stamp_disk(leaves, cx - max(r // 3, 1), cy - max(r // 3, 1), hr, params.leaf_highlight)

    return trunk, leaves


def combine(trunk: np.ndarray, leaves: np.ndarray) -> np.ndarray:
    """Composite leaves on top of trunk on a white background."""
    out = trunk.copy()
    mask = (leaves != 255).any(axis=-1)
    out[mask] = leaves[mask]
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

    def sprites(self) -> tuple[np.ndarray, np.ndarray]:
        return render(self.skeleton, self.params, size=self.size, seed=self.seed)

    def combined(self) -> np.ndarray:
        trunk, leaves = self.sprites()
        return combine(trunk, leaves)
