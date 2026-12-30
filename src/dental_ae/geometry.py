"""Voxelised remaining-stock geometry and a simple simulated milling path.

This is a deliberately simplified geometric proxy, not a validated CAD/CAM
material-removal kernel or a finite-element acoustic model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RemainingStock:
    length_mm: float = 40.0
    width_mm: float = 30.0
    height_mm: float = 10.0
    nx: int = 41
    ny: int = 31
    nz: int = 11
    pocket_y_mm: float = 15.0
    pocket_radius_mm: float = 3.0
    pocket_floor_z_mm: float = 6.0
    progress_x_mm: float = 0.0

    def __post_init__(self) -> None:
        self.x = np.linspace(0.0, self.length_mm, self.nx)
        self.y = np.linspace(0.0, self.width_mm, self.ny)
        self.z = np.linspace(0.0, self.height_mm, self.nz)
        self._rebuild_occupancy()

    def _rebuild_occupancy(self) -> None:
        xx, yy, zz = np.meshgrid(self.x, self.y, self.z, indexing="ij")
        removed = (
            (xx <= self.progress_x_mm)
            & (np.abs(yy - self.pocket_y_mm) <= self.pocket_radius_mm)
            & (zz >= self.pocket_floor_z_mm)
        )
        self.occupancy = (~removed).astype(np.uint8)

    def advance(self, progress_x_mm: float) -> None:
        """Advance the simulated cutter along a shallow straight pocket toolpath."""
        self.progress_x_mm = float(np.clip(progress_x_mm, 0.0, self.length_mm))
        self._rebuild_occupancy()

    def contains_solid(self, point_mm: np.ndarray) -> bool:
        x, y, z = np.asarray(point_mm, dtype=float)
        if not (0 <= x <= self.length_mm and 0 <= y <= self.width_mm and 0 <= z <= self.height_mm):
            return False
        ix = int(np.clip(round(x / self.length_mm * (self.nx - 1)), 0, self.nx - 1))
        iy = int(np.clip(round(y / self.width_mm * (self.ny - 1)), 0, self.ny - 1))
        iz = int(np.clip(round(z / self.height_mm * (self.nz - 1)), 0, self.nz - 1))
        return bool(self.occupancy[ix, iy, iz])

    def removed_fraction_along_ray(self, start_mm: np.ndarray, end_mm: np.ndarray, n: int = 40) -> float:
        """Estimate void fraction along a straight path through the voxel stock."""
        t = np.linspace(0.02, 0.98, n)
        points = np.asarray(start_mm)[None, :] + t[:, None] * (
            np.asarray(end_mm)[None, :] - np.asarray(start_mm)[None, :]
        )
        in_blank = (
            (points[:, 0] >= 0)
            & (points[:, 0] <= self.length_mm)
            & (points[:, 1] >= 0)
            & (points[:, 1] <= self.width_mm)
            & (points[:, 2] >= 0)
            & (points[:, 2] <= self.height_mm)
        )
        points_in = points[in_blank]
        if len(points_in) == 0:
            return 0.0
        ix = np.clip(np.rint(points_in[:, 0] / self.length_mm * (self.nx - 1)).astype(int), 0, self.nx - 1)
        iy = np.clip(np.rint(points_in[:, 1] / self.width_mm * (self.ny - 1)).astype(int), 0, self.ny - 1)
        iz = np.clip(np.rint(points_in[:, 2] / self.height_mm * (self.nz - 1)).astype(int), 0, self.nz - 1)
        solid = self.occupancy[ix, iy, iz].astype(bool)
        return float(1.0 - solid.mean())

    def tool_contact_position(self, progress_x_mm: float) -> np.ndarray:
        """Nominal contact point for the illustrative single-lane toolpath."""
        return np.array([progress_x_mm, self.pocket_y_mm, self.pocket_floor_z_mm])

    def as_dict(self) -> dict[str, float | int]:
        return {
            "length_mm": self.length_mm,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "nx": self.nx,
            "ny": self.ny,
            "nz": self.nz,
            "progress_x_mm": self.progress_x_mm,
        }
