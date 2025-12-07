#!/usr/bin/env python3
"""Evaluation script for GAN models."""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import logging
from pathlib import Path
import os
import sys
from typing import Tuple, Dict, Any
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gan_stabilization.models import (
    Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator,
    DCGenerator, DCDiscriminator
)
from gan_stabilization.data import create_dataloader
from gan_stabilization.evaluation import GANEvaluator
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
    """Main evaluation function."""
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(config.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dataloader
    dataset_config = config.dataset
    test_loader = create_dataloader(
        dataset_name=dataset_config.name,
        batch_size=dataset_config.batch_size,
        train=False,
        img_size=dataset_config.img_size,
        channels=dataset_config.channels,
        augment=False,
        num_workers=dataset_config.num_workers,
        root=config.paths.data_dir
    )
    
    logger.info(f"Dataset: {dataset_config.name}")
    logger.info(f"Test samples: {len(test_loader.dataset)}")
    
    # Create models
    generator, discriminator = create_models(config)
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    
    logger.info(f"Generator: {generator.__class__.__name__}")
    logger.info(f"Discriminator: {discriminator.__class__.__name__}")
    
    # Load checkpoint
    checkpoint_path = config.get('checkpoint_path', 'checkpoints/best_model.pth')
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
    
    # Create evaluator
    evaluator = GANEvaluator(device)
    
    # Get real images for evaluation
    logger.info("Loading real images for evaluation...")
    real_images = []
    for batch_images, _ in test_loader:
        real_images.append(batch_images.to(device))
        if len(real_images) * batch_images.size(0) >= config.evaluation.num_samples:
            break
    
    real_images = torch.cat(real_images, dim=0)[:config.evaluation.num_samples]
    logger.info(f"Loaded {len(real_images)} real images")
    
    # Evaluate model
    logger.info("Evaluating model...")
    eval_metrics = evaluator.evaluate_model(
        generator=generator,
        real_images=real_images,
        num_samples=config.evaluation.num_samples,
        z_dim=config.training.z_dim,
        batch_size=config.evaluation.batch_size
    )
    
    # Log evaluation metrics
    logger.info("Evaluation Results:")
    for key, value in eval_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Save evaluation results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(eval_metrics, f, indent=2)
    logger.info(f"Evaluation results saved to: {results_path}")
    
    # Generate and save samples
    logger.info("Generating samples...")
    samples = generate_samples(
        generator=generator,
        num_samples=config.evaluation.num_sample_images,
        z_dim=config.training.z_dim,
        device=device
    )
    
    # Save sample grid
    sample_path = output_dir / "evaluation_samples.png"
    save_image_grid(
        images=samples,
        filepath=str(sample_path),
        nrow=config.evaluation.sample_nrow,
        normalize=True
    )
    logger.info(f"Samples saved to: {sample_path}")
    
    # Generate interpolation samples
    logger.info("Generating interpolation samples...")
    z1 = torch.randn(1, config.training.z_dim).to(device)
    z2 = torch.randn(1, config.training.z_dim).to(device)
    
    generator.eval()
    with torch.no_grad():
        interpolated_samples = []
        for alpha in torch.linspace(0, 1, 10):
            z_interp = (1 - alpha) * z1 + alpha * z2
            img = generator(z_interp)
            interpolated_samples.append(img)
        
        interpolated_samples = torch.cat(interpolated_samples, dim=0)
    
    # Save interpolation grid
    interp_path = output_dir / "interpolation_samples.png"
    save_image_grid(
        images=interpolated_samples,
        filepath=str(interp_path),
        nrow=10,
        normalize=True
    )
    logger.info(f"Interpolation samples saved to: {interp_path}")
    
    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()
