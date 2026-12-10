"""The Mitsuba variant the sensors render with, and the Stokes film channel layout."""

from __future__ import annotations


class VariantError(ValueError):
    """The required Mitsuba variant is not compiled into the installed build."""


CHANNEL_NAMES = (
    "R",
    "G",
    "B",
    "S0.R",
    "S0.G",
    "S0.B",
    "S1.R",
    "S1.G",
    "S1.B",
    "S2.R",
    "S2.G",
    "S2.B",
    "S3.R",
    "S3.G",
    "S3.B",
)


VARIANT = "cuda_ad_spectral_polarized"


def require_variant() -> str:
    import mitsuba as mi

    if VARIANT not in mi.variants():
        raise VariantError(f"reason=variant_missing variant={VARIANT}")
    mi.set_variant(VARIANT)
    if mi.variant() != VARIANT:
        raise VariantError(f"reason=variant_mismatch variant={mi.variant()}")
    return VARIANT
