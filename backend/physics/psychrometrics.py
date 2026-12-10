import numpy as np
from numpy.typing import ArrayLike

from physics.properties import FloatOrArray


def wet_bulb_stull(t_dry_bulb_c: ArrayLike, relative_humidity_pct: ArrayLike) -> FloatOrArray:
    """Wet-bulb temperature at sea-level pressure, Stull (2011), J. Appl. Meteor. Climatol. 50.

    Valid for RH 5-99 % and -20..50 °C, error within about ±1 K.
    """
    t = np.asarray(t_dry_bulb_c, dtype=float)
    rh = np.clip(np.asarray(relative_humidity_pct, dtype=float), 5.0, 99.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )
