"""Utility functions for GAN training and evaluation."""

import torch
import numpy as np
import random
import logging
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path
import matplotlib.pyplot as plt
import torchvision.utils as vutils


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU).
    
    Returns:
        torch.device: The best available device.
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def compute_gradient_penalty(
    discriminator: torch.nn.Module, 
    real_samples: torch.Tensor, 
    fake_samples: torch.Tensor, 
    device: torch.device
) -> torch.Tensor:
    """Compute gradient penalty for WGAN-GP loss.
    
    Args:
        discriminator: The discriminator network.
        real_samples: Real image samples.
        fake_samples: Fake image samples from generator.
        device: Device to perform computation on.
        
    Returns:
        Gradient penalty tensor.
    """
    # Random weight term for interpolation between real and fake samples
    alpha = torch.rand(real_samples.size(0), 1, 1, 1).to(device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    
    # Discriminator output for interpolated images
    d_interpolates = discriminator(interpolates)
    
    # Compute the gradients of the output with respect to the interpolated images
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones(d_interpolates.size()).to(device),
        create_graph=True,
        retain_graph=True,
    )[0]
    
    # Compute the gradient penalty
    gradient_penalty = ((gradients.view(gradients.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def save_checkpoint(
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    epoch: int,
    loss_g: float,
    loss_d: float,
    filepath: str
) -> None:
    """Save model checkpoint.
    
    Args:
        generator: Generator model.
        discriminator: Discriminator model.
        optimizer_g: Generator optimizer.
        optimizer_d: Discriminator optimizer.
        epoch: Current epoch.
        loss_g: Generator loss.
        loss_d: Discriminator loss.
        filepath: Path to save checkpoint.
    """
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'optimizer_g_state_dict': optimizer_g.state_dict(),
        'optimizer_d_state_dict': optimizer_d.state_dict(),
        'loss_g': loss_g,
        'loss_d': loss_d,
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath: str,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer
) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint file.
        generator: Generator model.
        discriminator: Discriminator model.
        optimizer_g: Generator optimizer.
        optimizer_d: Discriminator optimizer.
        
    Returns:
        Dictionary containing checkpoint data.
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    
    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
    optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
    
    return checkpoint


def generate_samples(
    generator: torch.nn.Module,
    num_samples: int = 64,
    z_dim: int = 100,
    device: torch.device = None
) -> torch.Tensor:
    """Generate samples from the generator.
    
    Args:
        generator: Generator model.
        num_samples: Number of samples to generate.
        z_dim: Dimension of noise vector.
        device: Device to generate on.
        
    Returns:
        Generated samples tensor.
    """
    if device is None:
        device = next(generator.parameters()).device
    
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, z_dim).to(device)
        samples = generator(z)
    generator.train()
    
    return samples


def save_image_grid(
    images: torch.Tensor,
    filepath: str,
    nrow: int = 8,
    normalize: bool = True,
    value_range: Tuple[float, float] = None
) -> None:
    """Save a grid of images.
    
    Args:
        images: Tensor of images to save.
        filepath: Path to save the grid.
        nrow: Number of images per row.
        normalize: Whether to normalize the images.
        value_range: Range for normalization.
    """
    grid = vutils.make_grid(images, nrow=nrow, normalize=normalize, value_range=value_range)
    vutils.save_image(grid, filepath)


def plot_training_curves(
    losses_g: List[float],
    losses_d: List[float],
    filepath: str = None
) -> None:
    """Plot training loss curves.
    
    Args:
        losses_g: List of generator losses.
        losses_d: List of discriminator losses.
        filepath: Path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses_g, label='Generator Loss', alpha=0.8)
    plt.plot(losses_d, label='Discriminator Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.show()


def compute_inception_score(
    images: torch.Tensor,
    batch_size: int = 32,
    device: torch.device = None
) -> Tuple[float, float]:
    """Compute Inception Score for generated images.
    
    Args:
        images: Tensor of generated images.
        batch_size: Batch size for computation.
        device: Device to compute on.
        
    Returns:
        Tuple of (mean_score, std_score).
    """
    from torchvision.models import inception_v3
    from torch.nn.functional import softmax
    
    if device is None:
        device = next(images).device
    
    # Load pre-trained Inception model
    inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_model.eval()
    
    # Resize images to 299x299 for Inception
    if images.size(-1) != 299:
        images = torch.nn.functional.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
    
    # Ensure 3 channels
    if images.size(1) == 1:
        images = images.repeat(1, 3, 1, 1)
    
    # Normalize to [0, 1]
    images = (images + 1) / 2
    images = torch.clamp(images, 0, 1)
    
    # Compute predictions
    preds = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            pred = inception_model(batch)
            preds.append(softmax(pred, dim=1))
    
    preds = torch.cat(preds, dim=0)
    
    # Compute IS
    py = torch.mean(preds, dim=0)
    scores = []
    for pred in preds:
        scores.append(torch.sum(pred * torch.log(pred / py)))
    
    scores = torch.tensor(scores)
    mean_score = torch.exp(torch.mean(scores)).item()
    std_score = torch.std(scores).item()
    
    return mean_score, std_score


def compute_fid_score(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    batch_size: int = 32,
    device: torch.device = None
) -> float:
    """Compute Fréchet Inception Distance (FID) score.
    
    Args:
        real_images: Tensor of real images.
        fake_images: Tensor of fake images.
        batch_size: Batch size for computation.
        device: Device to compute on.
        
    Returns:
        FID score.
    """
    from torchvision.models import inception_v3
    from scipy.linalg import sqrtm
    
    if device is None:
        device = next(real_images).device
    
    # Load pre-trained Inception model
    inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_model.eval()
    
    def get_features(images):
        # Resize images to 299x299 for Inception
        if images.size(-1) != 299:
            images = torch.nn.functional.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        
        # Ensure 3 channels
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)
        
        # Normalize to [0, 1]
        images = (images + 1) / 2
        images = torch.clamp(images, 0, 1)
        
        # Compute features
        features = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                feat = inception_model(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    # Get features for real and fake images
    real_features = get_features(real_images)
    fake_features = get_features(fake_images)
    
    # Compute FID
    mu1, sigma1 = np.mean(real_features, axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = np.mean(fake_features, axis=0), np.cov(fake_features, rowvar=False)
    
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return fid


def create_noise(batch_size: int, z_dim: int, device: torch.device) -> torch.Tensor:
    """Create random noise tensor.
    
    Args:
        batch_size: Batch size.
        z_dim: Dimension of noise vector.
        device: Device to create noise on.
        
    Returns:
        Random noise tensor.
    """
    return torch.randn(batch_size, z_dim).to(device)


def interpolate_latent(
    generator: torch.nn.Module,
    z1: torch.Tensor,
    z2: torch.Tensor,
    steps: int = 10,
    device: torch.device = None
) -> torch.Tensor:
    """Interpolate between two latent vectors.
    
    Args:
        generator: Generator model.
        z1: First latent vector.
        z2: Second latent vector.
        steps: Number of interpolation steps.
        device: Device to interpolate on.
        
    Returns:
        Interpolated images tensor.
    """
    if device is None:
        device = next(generator.parameters()).device
    
    generator.eval()
    with torch.no_grad():
        alphas = torch.linspace(0, 1, steps).to(device)
        interpolated_images = []
        
        for alpha in alphas:
            z_interp = (1 - alpha) * z1 + alpha * z2
            img = generator(z_interp)
            interpolated_images.append(img)
        
        interpolated_images = torch.cat(interpolated_images, dim=0)
    
    generator.train()
    return interpolated_images
