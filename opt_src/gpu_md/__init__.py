"""Pure-GPU Molecular Dynamics engine for DPA4C Nano on MTT S5000.

Strict compliance:
  - TF32 disabled everywhere (mudnn.allow_tf32=False, tl.dot allow_tf32=False).
  - TORCH_USE_MUSA_DOUBLE_CAST=0.
  - FP64 positions, velocities, forces, kinetic energy, potential energy, and virial.
  - Pure conformational virial stress: stress_GPa = +virial_eV / |det(cell)| * 160.2176634.
  - Arbitrary triclinic cells and multi-image PBC neighbor lists.
  - Velocity Verlet for Layer 3 `short_nve` and BAOAB Langevin + multi-step MUSAGraph for Layer 4 `production`.
"""

from .constants import (
    AMU_A2_PS2_TO_EV,
    EV_A3_TO_GPA,
    FORCE_OVER_MASS_TO_A_PER_PS2,
    KB_EV_PER_K,
    SHIFT_BITS,
    SHIFT_MASK,
)

__all__ = [
    "AMU_A2_PS2_TO_EV",
    "EV_A3_TO_GPA",
    "FORCE_OVER_MASS_TO_A_PER_PS2",
    "KB_EV_PER_K",
    "SHIFT_BITS",
    "SHIFT_MASK",
]
