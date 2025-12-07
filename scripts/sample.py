#!/usr/bin/env python3
"""Sampling script for GAN models."""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import logging
from pathlib import Path
import os
import sys
from typing import Tuple
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gan_stabilization.models import (
    Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator,
    DCGenerator, DCDiscriminator
)
from gan_stabilization.utils import get_device, load_checkpoint, generate_samples, save_image_grid

logger = logging.getLogger(__name__)


def create_models(config: DictConfig) -> Tuple[nn.Module, nn.Module]:
    """Create generator and discriminator models."""
    model_config = config.model
    
    # Create generator
    generator_type = model_config.generator.type
    if generator_type == "Generator":
        generator = Generator(
            z_dim=model_config.generator.z_dim,
            img_size=model_config.generator.img_size,
            channels=model_config.generator.channels
        )
    elif generator_type == "SpectralNormGenerator":
        generator = SpectralNormGenerator(
            z_dim=model_config.generator.z_dim,
            img_size=model_config.generator.img_size,
            channels=model_config.generator.channels
        )
    elif generator_type == "DCGenerator":
        generator = DCGenerator(
            z_dim=model_config.generator.z_dim,
            img_size=model_config.generator.img_size,
            channels=model_config.generator.channels
        )
    else:
        raise ValueError(f"Unknown generator type: {generator_type}")
    
    # Create discriminator
    discriminator_type = model_config.discriminator.type
    if discriminator_type == "Discriminator":
        discriminator = Discriminator(
            img_size=model_config.discriminator.img_size,
            channels=model_config.discriminator.channels
        )
    elif discriminator_type == "SpectralNormDiscriminator":
        discriminator = SpectralNormDiscriminator(
            img_size=model_config.discriminator.img_size,
            channels=model_config.discriminator.channels
        )
    elif discriminator_type == "DCDiscriminator":
        discriminator = DCDiscriminator(
            img_size=model_config.discriminator.img_size,
            channels=model_config.discriminator.channels
        )
    else:
        raise ValueError(f"Unknown discriminator type: {discriminator_type}")
    
    return generator, discriminator


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main sampling function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Generate samples from GAN model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth",
                       help="Path to model checkpoint")
    parser.add_argument("--num_samples", type=int, default=64,
                       help="Number of samples to generate")
    parser.add_argument("--output", type=str, default="samples.png",
                       help="Output file path")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for generation")
    parser.add_argument("--interpolate", action="store_true",
                       help="Generate interpolation samples")
    parser.add_argument("--nrow", type=int, default=8,
                       help="Number of images per row in grid")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Set seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        logger.info(f"Set random seed to: {args.seed}")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create models
    generator, discriminator = create_models(config)
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    
    logger.info(f"Generator: {generator.__class__.__name__}")
    logger.info(f"Discriminator: {discriminator.__class__.__name__}")
    
    # Load checkpoint
    checkpoint_path = args.checkpoint
    if not Path(checkpoint_path).exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return
    
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    
    # Create dummy optimizers for loading
    optimizer_g = torch.optim.Adam(generator.parameters())
    optimizer_d = torch.optim.Adam(discriminator.parameters())
    
    checkpoint = load_checkpoint(
        filepath=checkpoint_path,
        generator=generator,
        discriminator=discriminator,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d
    )
    
    logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Generate samples
    if args.interpolate:
        logger.info("Generating interpolation samples...")
        
        generator.eval()
        with torch.no_grad():
            # Generate two random noise vectors
            z1 = torch.randn(1, config.training.z_dim).to(device)
            z2 = torch.randn(1, config.training.z_dim).to(device)
            
            # Interpolate between them
            interpolated_samples = []
            for alpha in torch.linspace(0, 1, args.num_samples):
                z_interp = (1 - alpha) * z1 + alpha * z2
                img = generator(z_interp)
                interpolated_samples.append(img)
            
            samples = torch.cat(interpolated_samples, dim=0)
    else:
        logger.info(f"Generating {args.num_samples} samples...")
        samples = generate_samples(
            generator=generator,
            num_samples=args.num_samples,
            z_dim=config.training.z_dim,
            device=device
        )
    
    # Save samples
    output_path = args.output
    save_image_grid(
        images=samples,
        filepath=output_path,
        nrow=args.nrow,
        normalize=True
    )
    logger.info(f"Samples saved to: {output_path}")
    
    logger.info("Sampling completed!")


if __name__ == "__main__":
    main()
