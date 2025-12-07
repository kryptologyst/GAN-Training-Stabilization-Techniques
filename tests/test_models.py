"""Unit tests for GAN stabilization models."""

import pytest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gan_stabilization.models import (
    Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator,
    DCGenerator, DCDiscriminator
)
from gan_stabilization.losses import (
    GradientPenaltyLoss, WassersteinLoss, HingeLoss, R1PenaltyLoss, R2PenaltyLoss
)
from gan_stabilization.utils import (
    set_seed, get_device, compute_gradient_penalty, generate_samples
)
from gan_stabilization.training import GANTrainer, StabilizedGANTrainer, EMA


class TestModels:
    """Test model architectures."""
    
    def test_generator_forward(self):
        """Test generator forward pass."""
        generator = Generator(z_dim=100, img_size=28, channels=1)
        z = torch.randn(4, 100)
        output = generator(z)
        
        assert output.shape == (4, 1, 28, 28)
        assert output.min() >= -1.0
        assert output.max() <= 1.0
    
    def test_discriminator_forward(self):
        """Test discriminator forward pass."""
        discriminator = Discriminator(img_size=28, channels=1)
        x = torch.randn(4, 1, 28, 28)
        output = discriminator(x)
        
        assert output.shape == (4, 1)
        assert output.min() >= 0.0
        assert output.max() <= 1.0
    
    def test_spectral_norm_generator(self):
        """Test spectral norm generator."""
        generator = SpectralNormGenerator(z_dim=100, img_size=28, channels=1)
        z = torch.randn(4, 100)
        output = generator(z)
        
        assert output.shape == (4, 1, 28, 28)
    
    def test_spectral_norm_discriminator(self):
        """Test spectral norm discriminator."""
        discriminator = SpectralNormDiscriminator(img_size=28, channels=1)
        x = torch.randn(4, 1, 28, 28)
        output = discriminator(x)
        
        assert output.shape == (4, 1)
    
    def test_dcgan_generator(self):
        """Test DCGAN generator."""
        generator = DCGenerator(z_dim=100, img_size=64, channels=3)
        z = torch.randn(4, 100)
        output = generator(z)
        
        assert output.shape == (4, 3, 64, 64)
    
    def test_dcgan_discriminator(self):
        """Test DCGAN discriminator."""
        discriminator = DCDiscriminator(img_size=64, channels=3)
        x = torch.randn(4, 3, 64, 64)
        output = discriminator(x)
        
        assert output.shape == (4, 1)


class TestLosses:
    """Test loss functions."""
    
    def test_gradient_penalty_loss(self):
        """Test gradient penalty loss."""
        discriminator = Discriminator(img_size=28, channels=1)
        gradient_penalty = GradientPenaltyLoss(lambda_gp=10.0)
        
        real_samples = torch.randn(4, 1, 28, 28)
        fake_samples = torch.randn(4, 1, 28, 28)
        device = torch.device('cpu')
        
        loss = gradient_penalty(discriminator, real_samples, fake_samples, device)
        
        assert loss.item() >= 0.0
        assert isinstance(loss, torch.Tensor)
    
    def test_wasserstein_loss(self):
        """Test Wasserstein loss."""
        wasserstein_loss = WassersteinLoss()
        
        predictions = torch.randn(4, 1)
        targets = torch.ones(4, 1)
        
        loss = wasserstein_loss(predictions, targets)
        
        assert isinstance(loss, torch.Tensor)
    
    def test_hinge_loss(self):
        """Test hinge loss."""
        hinge_loss = HingeLoss()
        
        predictions = torch.randn(4, 1)
        targets = torch.ones(4, 1)
        
        loss = hinge_loss(predictions, targets)
        
        assert loss.item() >= 0.0
        assert isinstance(loss, torch.Tensor)
    
    def test_r1_penalty_loss(self):
        """Test R1 penalty loss."""
        discriminator = Discriminator(img_size=28, channels=1)
        r1_penalty = R1PenaltyLoss(lambda_r1=10.0)
        
        real_samples = torch.randn(4, 1, 28, 28)
        
        loss = r1_penalty(discriminator, real_samples)
        
        assert loss.item() >= 0.0
        assert isinstance(loss, torch.Tensor)
    
    def test_r2_penalty_loss(self):
        """Test R2 penalty loss."""
        discriminator = Discriminator(img_size=28, channels=1)
        r2_penalty = R2PenaltyLoss(lambda_r2=10.0)
        
        fake_samples = torch.randn(4, 1, 28, 28)
        
        loss = r2_penalty(discriminator, fake_samples)
        
        assert loss.item() >= 0.0
        assert isinstance(loss, torch.Tensor)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Generate random numbers
        torch_rand = torch.rand(1)
        np_rand = np.random.rand(1)
        
        # Set seed again
        set_seed(42)
        
        # Generate random numbers again
        torch_rand2 = torch.rand(1)
        np_rand2 = np.random.rand(1)
        
        # Should be the same
        assert torch.allclose(torch_rand, torch_rand2)
        assert np.allclose(np_rand, np_rand2)
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_compute_gradient_penalty(self):
        """Test gradient penalty computation."""
        discriminator = Discriminator(img_size=28, channels=1)
        real_samples = torch.randn(4, 1, 28, 28)
        fake_samples = torch.randn(4, 1, 28, 28)
        device = torch.device('cpu')
        
        penalty = compute_gradient_penalty(discriminator, real_samples, fake_samples, device)
        
        assert penalty.item() >= 0.0
        assert isinstance(penalty, torch.Tensor)
    
    def test_generate_samples(self):
        """Test sample generation."""
        generator = Generator(z_dim=100, img_size=28, channels=1)
        device = torch.device('cpu')
        
        samples = generate_samples(generator, num_samples=4, z_dim=100, device=device)
        
        assert samples.shape == (4, 1, 28, 28)
        assert isinstance(samples, torch.Tensor)


class TestTraining:
    """Test training components."""
    
    def test_ema(self):
        """Test exponential moving average."""
        model = Generator(z_dim=100, img_size=28, channels=1)
        ema = EMA(model, decay=0.9)
        
        # Update EMA
        ema.update(model)
        
        # Check that shadow parameters exist
        assert len(ema.shadow) > 0
        
        # Apply shadow
        ema.apply_shadow(model)
        
        # Restore
        ema.restore(model)
    
    def test_gan_trainer_initialization(self):
        """Test GAN trainer initialization."""
        generator = Generator(z_dim=100, img_size=28, channels=1)
        discriminator = Discriminator(img_size=28, channels=1)
        device = torch.device('cpu')
        config = {
            'lr_g': 0.0002,
            'lr_d': 0.0002,
            'betas': (0.5, 0.999),
            'z_dim': 100
        }
        
        trainer = GANTrainer(generator, discriminator, device, config)
        
        assert trainer.generator == generator
        assert trainer.discriminator == discriminator
        assert trainer.device == device
    
    def test_stabilized_gan_trainer_initialization(self):
        """Test stabilized GAN trainer initialization."""
        generator = Generator(z_dim=100, img_size=28, channels=1)
        discriminator = Discriminator(img_size=28, channels=1)
        device = torch.device('cpu')
        config = {
            'lr_g': 0.0001,
            'lr_d': 0.0004,
            'betas': (0.0, 0.99),
            'z_dim': 100,
            'n_critic': 5,
            'lambda_gp': 10.0,
            'lambda_r1': 10.0,
            'ema_decay': 0.999
        }
        
        trainer = StabilizedGANTrainer(generator, discriminator, device, config)
        
        assert trainer.generator == generator
        assert trainer.discriminator == discriminator
        assert trainer.device == device
        assert trainer.ema is not None


if __name__ == "__main__":
    pytest.main([__file__])
