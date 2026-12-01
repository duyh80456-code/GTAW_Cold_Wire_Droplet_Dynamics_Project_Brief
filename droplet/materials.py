"""Liquid-metal properties near the melting point (handbook values, SI units).

Approximate literature values (e.g. Mills, "Recommended values of thermophysical properties for
selected commercial alloys", 2002; Iida & Guthrie). Surface tension of steels depends strongly on
oxygen/sulphur content, so treat sigma as uncertain by +/-20 %. CONFIRM the alloy of the wire used.
"""
from __future__ import annotations

from dataclasses import dataclass

G = 9.81  # m s^-2


@dataclass(frozen=True)
class Material:
    name: str
    rho: float     # kg m^-3
    sigma: float   # N m^-1
    mu: float      # Pa s


MATERIALS = {
    "steel_er70s6": Material("ER70S-6 low-carbon steel", rho=7000.0, sigma=1.6, mu=5.5e-3),
    # Liquid 304 stainless steel near the liquidus. LOOKED-UP handbook values (Mills 2002), NOT
    # measured on this wire; sigma in particular moves by +/-20 % with the S / O content.
    "stainless_304": Material("304 stainless steel (handbook values, not measured)",
                              rho=6900.0, sigma=1.6, mu=6.0e-3),
    "ss316l": Material("316L stainless steel", rho=6900.0, sigma=1.6, mu=6.0e-3),
    "ti64": Material("Ti-6Al-4V", rho=4100.0, sigma=1.5, mu=3.3e-3),
    "in718": Material("Inconel 718", rho=7400.0, sigma=1.8, mu=5.0e-3),
    "al5356": Material("Al-Mg 5356", rho=2380.0, sigma=0.86, mu=1.3e-3),
}


def get_material(name: str) -> Material:
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"Unknown material '{name}'. Known: {sorted(MATERIALS)}") from None
