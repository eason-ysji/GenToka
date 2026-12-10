"""
Codec utilities for the embedding pipeline.

This module provides:
- small shape helpers (e.g., inferring (H, W) from non-time value shapes),
- a lightweight embedding-dimension estimator for a given encoder + signal shape,
- a factory to build per-signal codec instances from the SignalSpec registry.

The utilities here are intentionally simple and mirror the behaviour of the corresponding codec implementations

The registry and codec factory must agree on the vector width before any
training batch is seen. The same metadata dt and native shape determine
the number of samples seen by chunking and output encoding. For a ranked
DCT the ordered index array is also a decoder contract: equal K alone
does not identify the same set/order of frequencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from collections.abc import Mapping
import numpy as np

from .dct3d_codec import DCT3DCodec
from .identity_codec import IdentityCodec
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..signal_spec import SignalSpecRegistry


# ----------------------------------------------------------------------------------------------------------------------
def infer_hw_from_values_shape(values_shape: tuple[int, ...]) -> tuple[int, int]:
    """
    Map values_shape (excluding time) to (H, W).

    Conventions:
      - () or (1,)     -> (1, 1)
      - (C,) with C>1  -> (C, 1)
      - (H, W)         -> (H, W)

    Parameters
    ----------
    values_shape : tuple[int, ...]
        Values shape for H/W inference.

    Returns
    -------
    tuple[int, int]
        Inferred H/W values from input values shape.

    Raises
    ------
    ValueError
        If unsupported `values_shape.

    """

    # Represent scalars and one-dimensional profiles on a canonical H-by-W spatial grid.
    if len(values_shape) == 0:
        return 1, 1
    if len(values_shape) == 1:
        c = int(values_shape[0])
        return (1, 1) if c == 1 else (c, 1)
    if len(values_shape) == 2:
        return int(values_shape[0]), int(values_shape[1])

    raise ValueError(f"Unsupported `values_shape={values_shape!r}` for H/W inference.")


# ----------------------------------------------------------------------------------------------------------------------
def _prod(shape: tuple[int, ...]) -> int:
    """Component-wise product of items in input shape."""
    out = 1
    for s in shape:
        out *= int(s)
    return int(out)


# ----------------------------------------------------------------------------------------------------------------------
def load_coeff_indices(config_dir: Path, rel_path: str) -> np.ndarray:
    """
    Load coefficient indices from a .npy file for rank mode DCT3D.

    The path is resolved relative to `config_dir`, which for trained models is `runs/<run_id>/embeddings/`.

    Parameters
    ----------
    config_dir : Path
        Base directory containing the indices (e.g., runs/<run_id>/embeddings/).
    rel_path : str
        Relative path to the .npy file.
        Example: "dct3d_indices/output_signal.npy"

    Returns
    -------
    np.ndarray
        1D array of coefficient indices (dtype: int32).

    Raises
    ------
    FileNotFoundError
        If resulting coefficient indices file from `config_dir` and `rel_path` is not found.
    ValueError
        If indices loaded from the coefficient indices file is not a 1D array.

    """

    full_path = config_dir / rel_path

    if not full_path.exists():
        raise FileNotFoundError(
            f"Coefficient indices file not found: {full_path}\n"
            f"Each training run saves its own indices to runs/<run_id>/embeddings/.\n"
            f"Original path: {rel_path}"
        )

    indices = np.load(full_path)
    if indices.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {indices.shape} from {full_path}.")

    return indices.astype(np.int32)


# ----------------------------------------------------------------------------------------------------------------------
def compute_embedding_dim_for_encoder(  # NOSONAR - Ignore cognitive complexity
    *,
    encoder_name: Literal["identity", "dct3d"],
    encoder_kwargs: Mapping[str, Any],
    values_shape: tuple[int, ...],
    dt: float,
    chunk_length_sec: float,
) -> int:
    """
    Compute the encoded dimension for a single chunk of a signal.

    Must mirror the codec behaviour (without executing the transform).

    Parameters
    ----------
    encoder_name : Literal["identity", "dct3d"]
        Encoder name in ["identity", "dct3d"].
    encoder_kwargs : Mapping[str, Any]
        Mapping (dict) of encoder keyword arguments.
    values_shape : tuple[int, ...]
        Values shape tuple.
    dt : float
        Sampling interval in seconds.
    chunk_length_sec : float
        Chunk length in seconds.

    Returns
    -------
    int
        Embedding dimension.

    Raises
    ------
    ValueError
        If `encoder_name` not in ["identity", "dct3d"].
        If `dt` not greater than 0.
        If `encoder_kwargs["num_coeffs"]` is not an int for DCT3D rank mode.

    The computation uses the role span in seconds and sampling interval dt in
    seconds to determine the native time-axis length. Identity retains every
    native element; DCT rectangular retention counts clamped H/W/T extents,
    whereas ranked retention uses the number of stored flat indices. The
    returned integer is the Linear layer's input/output width in the model.
    """

    if encoder_name not in ["identity", "dct3d"]:
        raise ValueError(f"Unknown encoder_name={encoder_name!r} in compute_embedding_dim_for_encoder.")

    if dt <= 0:
        raise ValueError(f"`dt` must be > 0, got {dt}.")

    # Use the same rounded sample count as chunking to make projection dimensions match codec outputs.
    n_samples = max(1, int(round(float(chunk_length_sec) / float(dt))))
    values_shape = tuple(values_shape or ())

    # ..................................................................................................................
    # Embedding computation based on encoder name
    # ..................................................................................................................

    # Identity encoder
    if encoder_name == "identity":
        spatial_dim = _prod(shape=values_shape)
        return int(n_samples * spatial_dim)

    # DCT3D encoder
    elif encoder_name == "dct3d":
        selection_mode = encoder_kwargs.get("selection_mode", "spatial")

        if selection_mode == "rank":
            # Rank mode: dimension is number of selected coefficients
            if "num_coeffs" not in encoder_kwargs:
                raise KeyError("`encoder_kwargs['num_coeffs']` is required for DCT3D rank mode.")
            num_coeffs = encoder_kwargs["num_coeffs"]
            if (not isinstance(num_coeffs, int)) or isinstance(num_coeffs, bool):
                raise ValueError("`encoder_kwargs['num_coeffs']` must be an int for DCT3D rank mode.")

            return num_coeffs

        else:  # -> I.e., selection_mode is "spatial"
            # Spatial mode: dimension is keep_h * keep_w * keep_t (clamped)
            H, W = infer_hw_from_values_shape(values_shape=values_shape)  # noqa - Ignore lowercase warning
            T = n_samples  # noqa - Ignore lowercase warning

            keep_h = int(encoder_kwargs.get("keep_h", H))
            keep_w = int(encoder_kwargs.get("keep_w", W))
            keep_t = int(encoder_kwargs.get("keep_t", T))

            h_eff = min(keep_h, H)
            w_eff = min(keep_w, W)
            t_eff = min(keep_t, T)

            return int(h_eff * w_eff * t_eff)



def build_codecs(  # NOSONAR - Ignore cognitive complexity
    signal_specs: SignalSpecRegistry, config_dir: Path | None = None
) -> dict[int, Any]:
    """
    Build one codec instance per signal.

    Parameters
    ----------
    signal_specs : SignalSpecRegistry
        Registry of signal specifications.
    config_dir : Path | None
        Base directory for loading coefficient indices (DCT3D rank mode only).
        Only required if any signal uses selection_mode="rank".
        Typically: runs/<run_id>/embeddings/
        For spatial mode or other encoders, this parameter is not needed.
        Optional. Default: None.

    Returns
    -------
    dict[int, Any]
        Mapping signal_id -> codec instance.

    Raises
    ------
    ValueError
        If `config_dir` is not available for DCT3D rank mode.
        If `encoder_name` attribute of an item in `signal_specs.specs` is not in
        ["dct3d", "identity"].
    KeyError
        If `encoder_kwargs["coeff_indices_path"]` is not available for DCT3D rank mode.

    Instantiate one codec per role-specific signal specification. Returns
    a sid-keyed mapping used directly by EmbedChunksTransform; native
    evaluation resolves the same codec with the signal name mapping.
    For ranked DCT, load the exact ordered indices from the configured file
    rather than generating a different selection at encode/decode time.
    """

    # Key codec instances by role-specific signal ID so train and eval share the registry mapping.
    codecs: dict[int, Any] = {}
    for spec in signal_specs.specs:
        if spec.encoder_name == "dct3d":
            kw = dict(spec.encoder_kwargs or {})
            selection_mode = kw.get("selection_mode", "spatial")

            if selection_mode == "rank":
                # Rank mode: load coefficient indices from .npy file
                if config_dir is None:
                    raise ValueError(
                        f"`config_dir` required for DCT3D rank mode (signal {spec.role}:{spec.name}). "
                        f"Pass config_dir=Path(run_dir) / 'embeddings' to build_codecs()."
                    )

                coeff_indices_path = kw.get("coeff_indices_path")
                if coeff_indices_path is None:
                    raise KeyError(
                        f"`encoder_kwargs['coeff_indices_path']` required for DCT3D rank mode "
                        f"(signal {spec.role}:{spec.name})."
                    )

                # Load indices
                coeff_indices = load_coeff_indices(config_dir=config_dir, rel_path=str(coeff_indices_path))

                # Build codec with loaded indices
                codec_kw = {
                    "keep_h": kw.get("keep_h", 1),  # Dummy values for rank mode
                    "keep_w": kw.get("keep_w", 1),
                    "keep_t": kw.get("keep_t", 1),
                    "selection_mode": "rank",
                    "coeff_indices": coeff_indices,
                    "coeff_shape": tuple(kw["coeff_shape"]) if "coeff_shape" in kw else None,
                }
                codecs[spec.signal_id] = DCT3DCodec(**codec_kw)
            else:
                # Spatial mode: use keep_h/w/t directly (no config_dir needed)
                codecs[spec.signal_id] = DCT3DCodec(**kw)

        elif spec.encoder_name == "identity":
            codecs[spec.signal_id] = IdentityCodec()

        else:
            raise ValueError(f"Unknown encoder_name={spec.encoder_name!r} for signal {spec.name!r}.")

    return codecs
