"""
Noise schedules for conditional diffusion over output embeddings.

DiffusionSchedule is shared by training and DDIM sampling. It has no
trainable parameters and does not inspect the context or signal roster.
Every coefficient vector of one window uses its same sampled t, while
different windows in training may use different indices. In sampling,
one descending schedule index is used across the batch per reverse step.
"""

from __future__ import annotations

import math

import torch


class DiffusionSchedule:
    """Precomputed DDPM forward-process coefficients.

    Index t runs from 0 (one noising step) to num_timesteps - 1; alpha_bars[t]
    is the cumulative product of (1 - beta) up to and including step t.
    All modalities of a sample share its timestep, independently of their
    coefficient vector lengths.
    """

    def __init__(
        self,
        *,
        num_timesteps: int = 1000,
        schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: torch.device | str | None = None,
    ) -> None:
        """
        Precompute float32 tensors of length num_timesteps on the chosen device.
        For a linear schedule beta_start/end define dimensionless per-step noise
        variances; cosine schedule instead derives betas from a cumulative cosine
        curve. The square-root cumulative coefficients support direct q_sample
        without traversing the intermediate noising steps.
        """
        if int(num_timesteps) <= 1:
            raise ValueError("`num_timesteps` must be > 1.")

        self.num_timesteps = int(num_timesteps)
        self.schedule = str(schedule).lower()

        if self.schedule == "linear":
            betas = torch.linspace(float(beta_start), float(beta_end), self.num_timesteps, dtype=torch.float32)
        elif self.schedule == "cosine":
            betas = self._cosine_betas(self.num_timesteps)
        else:
            raise ValueError("`schedule` must be either 'linear' or 'cosine'.")

        if device is not None:
            betas = betas.to(device)

        # Cache cumulative signal retention and the corresponding clean/noise scales for arbitrary timesteps.
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars)

    @staticmethod
    def _cosine_betas(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
        # Build the cosine curve in float64 before converting per-step betas to training precision.
        steps = int(num_timesteps) + 1
        x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
        alpha_bars = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alpha_bars = alpha_bars / alpha_bars[0]
        betas = 1.0 - (alpha_bars[1:] / alpha_bars[:-1])
        return betas.clamp(min=1e-8, max=0.999).float()

    def to(self, device: torch.device | str) -> "DiffusionSchedule":
        """Move all cached schedule tensors in place and return this same schedule object."""
        for name in (
            "betas",
            "alphas",
            "alpha_bars",
            "sqrt_alpha_bars",
            "sqrt_one_minus_alpha_bars",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def sample_timesteps(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """Draw B independent uniform integer noise indices (LongTensor(B,)) on the requested device."""
        return torch.randint(0, self.num_timesteps, (int(batch_size),), device=device, dtype=torch.long)

    @staticmethod
    def _expand(coeff: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Broadcast a per-example coefficient across all non-batch dimensions of the target.
        while coeff.ndim < target.ndim:
            coeff = coeff.unsqueeze(-1)
        return coeff

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sample q(x_t | x_0) using supplied Gaussian noise of x0's shape.

        t has shape (B,); coefficients are broadcast over the non-batch axes.

        For x0 and noise of shape (B, D_sid), gather alpha_bar by t and broadcast
        (B, 1) scales across D_sid. x0 is in the configured diffusion-normalized
        coefficient space; noise should already be sampled as standard Gaussian.
        Returns x_t with the same shape and dtype contract as these inputs.
        """
        # Draw x_t directly from the closed-form marginal without iterating through earlier noise steps.
        sqrt_ab = self._expand(self.sqrt_alpha_bars[t].to(device=x0.device, dtype=x0.dtype), x0)
        sqrt_omab = self._expand(self.sqrt_one_minus_alpha_bars[t].to(device=x0.device, dtype=x0.dtype), x0)
        return sqrt_ab * x0 + sqrt_omab * noise

    def target(
        self,
        *,
        objective: str,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Return the objective paired with q_sample: noise, clean x0 or velocity.

        Velocity is sqrt(alpha_bar) * noise - sqrt(1 - alpha_bar) * x0.
        """
        objective = str(objective).lower()
        if objective == "eps":
            return noise
        if objective == "x0":
            return x0
        # Velocity is the orthogonal combination of clean signal and sampled noise.
        if objective == "v":
            sqrt_ab = self._expand(self.sqrt_alpha_bars[t].to(device=x0.device, dtype=x0.dtype), x0)
            sqrt_omab = self._expand(self.sqrt_one_minus_alpha_bars[t].to(device=x0.device, dtype=x0.dtype), x0)
            return sqrt_ab * noise - sqrt_omab * x0
        raise ValueError("Diffusion objective must be one of: eps, x0, v.")

    def prediction_to_x0_eps(
        self,
        *,
        objective: str,
        prediction: torch.Tensor,
        x_t: torch.Tensor,
        t_value: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convert any supported model objective to clean x0 and noise estimates.

        Sampling uses a single t_value for the entire batch at each reverse step.
        Computations use float32 even when the denoiser runs in mixed precision.

        Return two float32 tensors shaped like x_t. For eps objective, recover x0
        from predicted noise; for x0 objective, recover noise from predicted clean
        state; velocity gives the equivalent rotated coordinates. The sampler
        uses both estimates for its next DDIM update regardless of training
        parameterization.
        """
        objective = str(objective).lower()
        # Convert the model's chosen prediction parameterization into the common sampling quantities in float32.
        alpha_bar = self.alpha_bars[int(t_value)].to(device=x_t.device, dtype=torch.float32).clamp_min(1e-12)
        sqrt_ab = torch.sqrt(alpha_bar)
        sqrt_omab = torch.sqrt((1.0 - alpha_bar).clamp_min(1e-12))
        prediction = prediction.to(device=x_t.device, dtype=torch.float32)
        x_t = x_t.to(device=x_t.device, dtype=torch.float32)

        if objective == "eps":
            eps_pred = prediction
            x0_pred = (x_t - sqrt_omab * eps_pred) / sqrt_ab
        elif objective == "x0":
            x0_pred = prediction
            eps_pred = (x_t - sqrt_ab * x0_pred) / sqrt_omab
        elif objective == "v":
            v_pred = prediction
            x0_pred = sqrt_ab * x_t - sqrt_omab * v_pred
            eps_pred = sqrt_omab * x_t + sqrt_ab * v_pred
        else:
            raise ValueError("Diffusion objective must be one of: eps, x0, v.")

        return x0_pred, eps_pred
