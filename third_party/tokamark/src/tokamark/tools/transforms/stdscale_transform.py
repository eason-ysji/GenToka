"""Apply a diagnostic's stored affine standardization before window encoding.

A sample carries time coordinates and a values array. The mean and standard
deviation passed to the constructor are shared across calls. For available
values the result is (values - mean) / std, with the same axes and time grid.
A missing values array remains missing for downstream availability checks.

Docstring reference: https://numpydoc.readthedocs.io/en/latest/format.html
Python style reference: https://google.github.io/styleguide/pyguide.html
"""

from collections.abc import Mapping
from typing import Any


# ======================================================================================================================
class StdScalingTransform:
    """
    STD scaling transform.

    Methods
    -------
    __call__(dict_)
        Apply the stored mean and standard deviation to the values on every time slice.

    """

    # ------------------------------------------------------------------------------------------------------------------
    def __init__(self, mean: float, std: float) -> None:
        """
        Initialize class attributes.

        Parameters
        ----------
        mean : float
            Input mean.
        std : float
            Input STD.

        Returns
        -------
        # None  # REMARK: Commented out to avoid type checking errors, as this is a callable class.

        """

        self.mean = mean
        self.std = std

    # ------------------------------------------------------------------------------------------------------------------
    def __call__(self, dict_: Mapping[str, Any]) -> dict[str, Any]:
        """
        Apply the stored mean and standard deviation to the values on every time slice.

        Parameters
        ----------
        dict_ : Mapping[str, Any]
            Dictionary with "time" and "values" keys with corresponding values.

        Returns
        -------
        dict[str, Any]
            Original time coordinates and standardized values with their input shape.

        """

        values = dict_["values"]
        # Only the measured values change scale. The original time coordinates still define the window.
        if values is not None:
            values = (values - self.mean) / self.std

        return {"time": dict_["time"], "values": values}

    # ------------------------------------------------------------------------------------------------------------------
