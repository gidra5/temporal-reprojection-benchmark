"""Measured camera turns in degrees, with finer spacing at cube tangency."""
YAW_DEGREES = sorted({i / 2 for i in range(61)} | {i / 10 for i in range(140,161)})
