#!/usr/bin/env python3
"""Training script for GAN with stabilization techniques."""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import logging
from pathlib import Path
import os
import sys
from typing import Tuple

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gan_stabilization.models import (
    Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator,
    DCGenerator, DCDiscriminator
)
from gan_stabilization.training import GANTrainer, StabilizedGANTrainer, DataAugmentationTrainer
from gan_stabilization.data import create_dataloader, get_dataset_info
from gan_stabilization.evaluation import GANEvaluator
from gan_stabilization.utils import (
    set_seed, get_device, save_checkpoint, load_checkpoint, 
    generate_samples, save_image_grid, plot_training_curves
)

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


def create_trainer(
    generator: nn.Module,
    discriminator: nn.Module,
    device: torch.device,
    config: DictConfig
) -> GANTrainer:
    """Create trainer based on configuration."""
    trainer_type = config.training.trainer_type
    
    if trainer_type == "GANTrainer":
        trainer = GANTrainer(generator, discriminator, device, config.training)
    elif trainer_type == "StabilizedGANTrainer":
        trainer = StabilizedGANTrainer(generator, discriminator, device, config.training)
    elif trainer_type == "DataAugmentationTrainer":
        trainer = DataAugmentationTrainer(generator, discriminator, device, config.training)
    else:
        raise ValueError(f"Unknown trainer type: {trainer_type}")
    
    return trainer


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main training function."""
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Set seed
    set_seed(config.seed)
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create output directories
    output_dir = Path(config.paths.output_dir)
    checkpoint_dir = Path(config.paths.checkpoint_dir)
    log_dir = Path(config.paths.log_dir)
    
    for dir_path in [output_dir, checkpoint_dir, log_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create dataloaders
    dataset_config = config.dataset
    train_loader = create_dataloader(
        dataset_name=dataset_config.name,
        batch_size=dataset_config.batch_size,
        train=True,
        img_size=dataset_config.img_size,
        channels=dataset_config.channels,
        augment=dataset_config.augment,
        num_workers=dataset_config.num_workers,
        root=config.paths.data_dir
    )
    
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
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Test samples: {len(test_loader.dataset)}")
    
    # Create models
    generator, discriminator = create_models(config)
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    
    logger.info(f"Generator: {generator.__class__.__name__}")
    logger.info(f"Discriminator: {discriminator.__class__.__name__}")
    
    # Create trainer
    trainer = create_trainer(generator, discriminator, device, config)
    logger.info(f"Trainer: {trainer.__class__.__name__}")
    
    # Create evaluator
    evaluator = GANEvaluator(device)
    
    # Training loop
    num_epochs = config.training.num_epochs
    best_fid = float('inf')
    
    for epoch in range(num_epochs):
        # Train for one epoch
        train_metrics = trainer.train_epoch(train_loader, epoch)
        
        # Log training metrics
        logger.info(f"Epoch {epoch+1}/{num_epochs}")
        for key, value in train_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Evaluation
        if (epoch + 1) % config.evaluation.eval_every_n_epochs == 0:
            logger.info("Evaluating model...")
            
            # Get real images for evaluation
            real_images = []
            for batch_images, _ in test_loader:
                real_images.append(batch_images.to(device))
                if len(real_images) * batch_images.size(0) >= config.evaluation.num_samples:
                    break
            
            real_images = torch.cat(real_images, dim=0)[:config.evaluation.num_samples]
            
            # Evaluate model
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
            
            # Save best model
            if eval_metrics['fid_score'] < best_fid:
                best_fid = eval_metrics['fid_score']
                save_checkpoint(
                    generator=generator,
                    discriminator=discriminator,
                    optimizer_g=trainer.optimizer_g,
                    optimizer_d=trainer.optimizer_d,
                    epoch=epoch,
                    loss_g=train_metrics['loss_g'],
                    loss_d=train_metrics['loss_d'],
                    filepath=str(checkpoint_dir / "best_model.pth")
                )
                logger.info(f"New best model saved with FID: {best_fid:.4f}")
        
        # Generate and save samples
        if (epoch + 1) % config.logging.generate_samples_every_n_epochs == 0:
            logger.info("Generating samples...")
            
            samples = generate_samples(
                generator=generator,
                num_samples=config.evaluation.num_sample_images,
                z_dim=config.training.z_dim,
                device=device
            )
            
            # Save sample grid
            sample_path = output_dir / f"samples_epoch_{epoch+1}.png"
            save_image_grid(
                images=samples,
                filepath=str(sample_path),
                nrow=config.evaluation.sample_nrow,
                normalize=True
            )
            logger.info(f"Samples saved to: {sample_path}")
        
        # Save checkpoint
        if (epoch + 1) % config.logging.save_every_n_epochs == 0:
            save_checkpoint(
                generator=generator,
                discriminator=discriminator,
                optimizer_g=trainer.optimizer_g,
                optimizer_d=trainer.optimizer_d,
                epoch=epoch,
                loss_g=train_metrics['loss_g'],
                loss_d=train_metrics['loss_d'],
                filepath=str(checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth")
            )
    
    # Plot training curves
    plot_path = output_dir / "training_curves.png"
    plot_training_curves(
        losses_g=trainer.losses_g,
        losses_d=trainer.losses_d,
        filepath=str(plot_path)
    )
    logger.info(f"Training curves saved to: {plot_path}")
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
