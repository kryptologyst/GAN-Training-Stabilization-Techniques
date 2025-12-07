"""Training modules for GAN with stabilization techniques."""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Any
import logging
from tqdm import tqdm
import numpy as np
from pathlib import Path

from .models import Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator
from .losses import GradientPenaltyLoss, WassersteinLoss, HingeLoss, R1PenaltyLoss, R2PenaltyLoss
from .utils import save_checkpoint, load_checkpoint, generate_samples, save_image_grid


logger = logging.getLogger(__name__)


class EMA:
    """Exponential Moving Average for model parameters."""
    
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self, model: nn.Module) -> None:
        """Apply EMA parameters to model."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self, model: nn.Module) -> None:
        """Restore original parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


class GANTrainer:
    """Basic GAN trainer with standard training loop."""
    
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        config: Dict[str, Any]
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.config = config
        
        # Loss functions
        self.adversarial_loss = nn.BCELoss()
        
        # Optimizers
        self.optimizer_g = optim.Adam(
            generator.parameters(),
            lr=config.get('lr_g', 0.0002),
            betas=config.get('betas', (0.5, 0.999))
        )
        self.optimizer_d = optim.Adam(
            discriminator.parameters(),
            lr=config.get('lr_d', 0.0002),
            betas=config.get('betas', (0.5, 0.999))
        )
        
        # Training history
        self.losses_g = []
        self.losses_d = []
        
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.generator.train()
        self.discriminator.train()
        
        epoch_loss_g = 0.0
        epoch_loss_d = 0.0
        
        for batch_idx, (real_images, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
            real_images = real_images.to(self.device)
            batch_size = real_images.size(0)
            
            # Create labels
            real_labels = torch.ones(batch_size, 1).to(self.device)
            fake_labels = torch.zeros(batch_size, 1).to(self.device)
            
            # Train Discriminator
            self.optimizer_d.zero_grad()
            
            # Real images
            real_outputs = self.discriminator(real_images)
            d_loss_real = self.adversarial_loss(real_outputs, real_labels)
            
            # Fake images
            z = torch.randn(batch_size, self.config.get('z_dim', 100)).to(self.device)
            fake_images = self.generator(z)
            fake_outputs = self.discriminator(fake_images.detach())
            d_loss_fake = self.adversarial_loss(fake_outputs, fake_labels)
            
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            self.optimizer_d.step()
            
            # Train Generator
            self.optimizer_g.zero_grad()
            
            fake_outputs = self.discriminator(fake_images)
            g_loss = self.adversarial_loss(fake_outputs, real_labels)
            g_loss.backward()
            self.optimizer_g.step()
            
            epoch_loss_g += g_loss.item()
            epoch_loss_d += d_loss.item()
        
        avg_loss_g = epoch_loss_g / len(dataloader)
        avg_loss_d = epoch_loss_d / len(dataloader)
        
        self.losses_g.append(avg_loss_g)
        self.losses_d.append(avg_loss_d)
        
        return {
            'loss_g': avg_loss_g,
            'loss_d': avg_loss_d
        }


class StabilizedGANTrainer:
    """Advanced GAN trainer with multiple stabilization techniques."""
    
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        config: Dict[str, Any]
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.config = config
        
        # Loss functions
        self.gradient_penalty = GradientPenaltyLoss(
            lambda_gp=config.get('lambda_gp', 10.0)
        )
        self.wasserstein_loss = WassersteinLoss()
        self.hinge_loss = HingeLoss()
        self.r1_penalty = R1PenaltyLoss(
            lambda_r1=config.get('lambda_r1', 10.0)
        )
        self.r2_penalty = R2PenaltyLoss(
            lambda_r2=config.get('lambda_r2', 10.0)
        )
        
        # Optimizers with different learning rates (TTUR)
        self.optimizer_g = optim.Adam(
            generator.parameters(),
            lr=config.get('lr_g', 0.0001),
            betas=config.get('betas', (0.0, 0.99))
        )
        self.optimizer_d = optim.Adam(
            discriminator.parameters(),
            lr=config.get('lr_d', 0.0004),
            betas=config.get('betas', (0.0, 0.99))
        )
        
        # EMA for generator
        self.ema = EMA(generator, decay=config.get('ema_decay', 0.999))
        
        # Training history
        self.losses_g = []
        self.losses_d = []
        self.gradient_penalties = []
        self.r1_penalties = []
        
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch with stabilization techniques."""
        self.generator.train()
        self.discriminator.train()
        
        epoch_loss_g = 0.0
        epoch_loss_d = 0.0
        epoch_gp = 0.0
        epoch_r1 = 0.0
        
        for batch_idx, (real_images, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
            real_images = real_images.to(self.device)
            batch_size = real_images.size(0)
            
            # Train Discriminator
            self.optimizer_d.zero_grad()
            
            # Real images
            real_outputs = self.discriminator(real_images)
            d_loss_real = self.wasserstein_loss(real_outputs, torch.ones_like(real_outputs))
            
            # Fake images
            z = torch.randn(batch_size, self.config.get('z_dim', 100)).to(self.device)
            fake_images = self.generator(z)
            fake_outputs = self.discriminator(fake_images.detach())
            d_loss_fake = self.wasserstein_loss(fake_outputs, -torch.ones_like(fake_outputs))
            
            # Gradient penalty
            gp = self.gradient_penalty(self.discriminator, real_images, fake_images, self.device)
            
            # R1 penalty
            r1 = self.r1_penalty(self.discriminator, real_images)
            
            d_loss = d_loss_real + d_loss_fake + gp + r1
            d_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
            
            self.optimizer_d.step()
            
            # Train Generator (every n_critic steps)
            if batch_idx % self.config.get('n_critic', 1) == 0:
                self.optimizer_g.zero_grad()
                
                fake_outputs = self.discriminator(fake_images)
                g_loss = self.wasserstein_loss(fake_outputs, torch.ones_like(fake_outputs))
                g_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
                
                self.optimizer_g.step()
                
                # Update EMA
                self.ema.update(self.generator)
                
                epoch_loss_g += g_loss.item()
            
            epoch_loss_d += d_loss.item()
            epoch_gp += gp.item()
            epoch_r1 += r1.item()
        
        avg_loss_g = epoch_loss_g / (len(dataloader) // self.config.get('n_critic', 1))
        avg_loss_d = epoch_loss_d / len(dataloader)
        avg_gp = epoch_gp / len(dataloader)
        avg_r1 = epoch_r1 / len(dataloader)
        
        self.losses_g.append(avg_loss_g)
        self.losses_d.append(avg_loss_d)
        self.gradient_penalties.append(avg_gp)
        self.r1_penalties.append(avg_r1)
        
        return {
            'loss_g': avg_loss_g,
            'loss_d': avg_loss_d,
            'gradient_penalty': avg_gp,
            'r1_penalty': avg_r1
        }
    
    def generate_samples(self, num_samples: int = 64) -> torch.Tensor:
        """Generate samples using EMA generator."""
        # Apply EMA parameters
        self.ema.apply_shadow(self.generator)
        
        samples = generate_samples(
            self.generator,
            num_samples=num_samples,
            z_dim=self.config.get('z_dim', 100),
            device=self.device
        )
        
        # Restore original parameters
        self.ema.restore(self.generator)
        
        return samples


class DataAugmentationTrainer(StabilizedGANTrainer):
    """GAN trainer with data augmentation techniques."""
    
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        config: Dict[str, Any]
    ) -> None:
        super().__init__(generator, discriminator, device, config)
        
        # Data augmentation
        self.augment_prob = config.get('augment_prob', 0.5)
        self.consistency_loss = nn.MSELoss()
        
    def augment_batch(self, images: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation to batch."""
        if torch.rand(1).item() < self.augment_prob:
            # Random horizontal flip
            if torch.rand(1).item() < 0.5:
                images = torch.flip(images, dims=[3])
            
            # Random rotation
            if torch.rand(1).item() < 0.5:
                angle = torch.rand(1).item() * 10 - 5  # -5 to 5 degrees
                images = torchvision.transforms.functional.rotate(images, angle)
            
            # Random noise
            if torch.rand(1).item() < 0.5:
                noise = torch.randn_like(images) * 0.01
                images = images + noise
        
        return images
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch with data augmentation."""
        self.generator.train()
        self.discriminator.train()
        
        epoch_loss_g = 0.0
        epoch_loss_d = 0.0
        epoch_gp = 0.0
        epoch_r1 = 0.0
        epoch_consistency = 0.0
        
        for batch_idx, (real_images, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
            real_images = real_images.to(self.device)
            batch_size = real_images.size(0)
            
            # Apply data augmentation
            augmented_images = self.augment_batch(real_images)
            
            # Train Discriminator
            self.optimizer_d.zero_grad()
            
            # Real images (original and augmented)
            real_outputs = self.discriminator(real_images)
            aug_outputs = self.discriminator(augmented_images)
            
            d_loss_real = self.wasserstein_loss(real_outputs, torch.ones_like(real_outputs))
            d_loss_aug = self.wasserstein_loss(aug_outputs, torch.ones_like(aug_outputs))
            
            # Consistency loss
            consistency_loss = self.consistency_loss(real_outputs, aug_outputs)
            
            # Fake images
            z = torch.randn(batch_size, self.config.get('z_dim', 100)).to(self.device)
            fake_images = self.generator(z)
            fake_outputs = self.discriminator(fake_images.detach())
            d_loss_fake = self.wasserstein_loss(fake_outputs, -torch.ones_like(fake_outputs))
            
            # Gradient penalty
            gp = self.gradient_penalty(self.discriminator, real_images, fake_images, self.device)
            
            # R1 penalty
            r1 = self.r1_penalty(self.discriminator, real_images)
            
            d_loss = d_loss_real + d_loss_aug + d_loss_fake + gp + r1 + consistency_loss
            d_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
            
            self.optimizer_d.step()
            
            # Train Generator
            if batch_idx % self.config.get('n_critic', 1) == 0:
                self.optimizer_g.zero_grad()
                
                fake_outputs = self.discriminator(fake_images)
                g_loss = self.wasserstein_loss(fake_outputs, torch.ones_like(fake_outputs))
                g_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
                
                self.optimizer_g.step()
                
                # Update EMA
                self.ema.update(self.generator)
                
                epoch_loss_g += g_loss.item()
            
            epoch_loss_d += d_loss.item()
            epoch_gp += gp.item()
            epoch_r1 += r1.item()
            epoch_consistency += consistency_loss.item()
        
        avg_loss_g = epoch_loss_g / (len(dataloader) // self.config.get('n_critic', 1))
        avg_loss_d = epoch_loss_d / len(dataloader)
        avg_gp = epoch_gp / len(dataloader)
        avg_r1 = epoch_r1 / len(dataloader)
        avg_consistency = epoch_consistency / len(dataloader)
        
        self.losses_g.append(avg_loss_g)
        self.losses_d.append(avg_loss_d)
        self.gradient_penalties.append(avg_gp)
        self.r1_penalties.append(avg_r1)
        
        return {
            'loss_g': avg_loss_g,
            'loss_d': avg_loss_d,
            'gradient_penalty': avg_gp,
            'r1_penalty': avg_r1,
            'consistency_loss': avg_consistency
        }
