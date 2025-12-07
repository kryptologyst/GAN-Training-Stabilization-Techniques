"""GAN Training Stabilization Techniques Package.

This package provides comprehensive implementations of various GAN stabilization
techniques including gradient penalty, spectral normalization, exponential moving
averages, and more advanced methods.
"""

__version__ = "0.1.0"
__author__ = "AI Projects"

from .models import Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator
from .losses import GradientPenaltyLoss, WassersteinLoss, HingeLoss
from .training import GANTrainer, StabilizedGANTrainer
from .utils import set_seed, get_device, compute_gradient_penalty

__all__ = [
    "Generator",
    "Discriminator", 
    "SpectralNormGenerator",
    "SpectralNormDiscriminator",
    "GradientPenaltyLoss",
    "WassersteinLoss",
    "HingeLoss",
    "GANTrainer",
    "StabilizedGANTrainer",
    "set_seed",
    "get_device",
    "compute_gradient_penalty",
]
