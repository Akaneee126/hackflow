"""4-DOF kinematics: base yaw + shoulder/elbow/wrist pitch (tool kept horizontal or down).

Units: mm and radians. Joint order: [base, shoulder, elbow, wrist], pitch measured from
the horizontal forward direction, elbow/wrist relative to the previous link.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ArmGeometry:
    link1_mm: float   # shoulder -> elbow
    link2_mm: float   # elbow -> wrist
    tool_mm: float    # wrist -> tool tip, along tool direction
    base_height_mm: float  # shoulder axis height above arm base origin

    @property
    def max_reach_mm(self) -> float:
        return self.link1_mm + self.link2_mm + self.tool_mm


def forward(q, g: ArmGeometry, tool_pitch: float = -math.pi / 2) -> tuple[float, float, float]:
    base, a1, a2, a3 = q
    rho = g.link1_mm * math.cos(a1) + g.link2_mm * math.cos(a1 + a2)
    rho += g.tool_mm * math.cos(a1 + a2 + a3)
    z = g.base_height_mm + g.link1_mm * math.sin(a1) + g.link2_mm * math.sin(a1 + a2)
    z += g.tool_mm * math.sin(a1 + a2 + a3)
    return rho * math.cos(base), rho * math.sin(base), z


def inverse(x: float, y: float, z: float, g: ArmGeometry,
            tool_pitch: float = -math.pi / 2, elbow_up: bool = True) -> list[float]:
    """Tool tip at (x, y, z) with the given tool pitch (default: pointing straight down)."""
    base = math.atan2(y, x)
    # Wrist centre: back off the tool length along the tool direction.
    rho_w = math.hypot(x, y) - g.tool_mm * math.cos(tool_pitch)
    z_w = z - g.base_height_mm - g.tool_mm * math.sin(tool_pitch)
    d2 = rho_w ** 2 + z_w ** 2
    if d2 > (g.link1_mm + g.link2_mm) ** 2 or d2 < (g.link1_mm - g.link2_mm) ** 2:
        raise ValueError(f"target out of reach: planar dist {math.sqrt(d2):.1f} mm")
    cos_a2 = (d2 - g.link1_mm ** 2 - g.link2_mm ** 2) / (2 * g.link1_mm * g.link2_mm)
    cos_a2 = max(-1.0, min(1.0, cos_a2))
    a2_abs = math.acos(cos_a2)
    # elbow_up: elbow sits above the shoulder-wrist line (typical tabletop pose).
    a2 = -a2_abs if elbow_up else a2_abs
    a1 = math.atan2(z_w, rho_w) - math.atan2(g.link2_mm * math.sin(a2),
                                             g.link1_mm + g.link2_mm * math.cos(a2))
    a3 = tool_pitch - (a1 + a2)
    return [base, a1, a2, a3]
