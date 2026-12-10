# Expose the complete conditional diffusion model; its token encoder and backbone remain implementation details.
"""GenToka model entry point. Instantiate DiffusionMultiModalTransformer using the signal registry and resolved backbone configuration before training or sampling."""
from .diffusion_mmt import DiffusionMultiModalTransformer

__all__ = ["DiffusionMultiModalTransformer"]
