"""
Shared constants for the MMT token pipeline.

This module defines:
- integer codes for token roles (context/input, actuator, output),
- explicit PAD semantics for token-level fields (ID, role, modality, position).

These values are used consistently across transforms, collation, and model code to ensure padding and masking are
unambiguous and never collide with real signal IDs or semantic roles.

Valid roles are 0=input/context, 1=actuator, 2=output. Signal and modality
IDs are registry-local nonnegative integers. Position zero is the PAD
sentinel, while valid relative context positions start at one. Collation
writes these sentinels on dropped context entries; the context encoder
uses the sentinel tests together with the length-based padding mask.
TIME_FLOAT_TOL has units of seconds; FLOAT_STABILITY_EPS is a numerical
denominator floor, not a time tolerance.
"""

# Floating-point tolerance for time-based window/chunk comparisons (seconds)
TIME_FLOAT_TOL = 1e-12

# Small epsilon added to denominators / used as a floor to avoid exact zero (numerical stability)
FLOAT_STABILITY_EPS = 1e-8

# Token roles
# Roles label valid tokens independently of their signal and modality IDs.
ROLE_CONTEXT = 0
ROLE_ACTUATOR = 1
ROLE_OUTPUT = 2

# Explicit PAD semantics for token-level fields
PAD_ID = -1  # never a real signal_id
PAD_ROLE = -1  # no semantic role
PAD_MOD = -1  # no modality
PAD_POS = 0  # arbitrary, unused by model for PAD
