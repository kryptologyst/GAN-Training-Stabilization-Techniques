"""Enhanced GAN models with stabilization techniques."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class Generator(nn.Module):
    """Generator network for GAN that maps noise to images.
    
    Args:
        z_dim: Dimension of the input noise vector. Defaults to 100.
        img_size: Size of the generated image (assumes square). Defaults to 28.
        channels: Number of output channels. Defaults to 1.
    """
    
    def __init__(self, z_dim: int = 100, img_size: int = 28, channels: int = 1) -> None:
        super(Generator, self).__init__()
        self.z_dim = z_dim
        self.img_size = img_size
        self.channels = channels
        
        # Calculate the size after convolutions
        self.init_size = img_size // 4
        
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * self.init_size * self.init_size),
            nn.BatchNorm1d(128 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1),
            nn.Tanh()
        )
        
        # Initialize weights
        self._initialize_weights()
 
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass of the generator.
        
        Args:
            z: Input noise tensor of shape (batch_size, z_dim).
            
        Returns:
            Generated image tensor of shape (batch_size, channels, img_size, img_size).
        """
        out = self.fc(z)
        out = out.view(out.size(0), 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class Discriminator(nn.Module):
    """Discriminator network for GAN that classifies real vs fake images.
    
    Args:
        img_size: Size of the input image (assumes square). Defaults to 28.
        channels: Number of input channels. Defaults to 1.
    """
    
    def __init__(self, img_size: int = 28, channels: int = 1) -> None:
        super(Discriminator, self).__init__()
        self.img_size = img_size
        self.channels = channels
        
        def discriminator_block(in_filters: int, out_filters: int, bn: bool = True) -> nn.Module:
            """Create a discriminator block."""
            block = [nn.Conv2d(in_filters, out_filters, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
            if bn:
                block.append(nn.BatchNorm2d(out_filters, 0.8))
            return nn.Sequential(*block)
        
        self.model = nn.Sequential(
            *discriminator_block(channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128),
        )
        
        # Calculate the size after convolutions
        ds_size = img_size // 2**4
        self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size**2, 1), nn.Sigmoid())
        
        # Initialize weights
        self._initialize_weights()
 
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the discriminator.
        
        Args:
            x: Input image tensor of shape (batch_size, channels, img_size, img_size).
            
        Returns:
            Classification score tensor of shape (batch_size, 1).
        """
        out = self.model(x)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity


class SpectralNormGenerator(nn.Module):
    """Generator with spectral normalization for improved stability.
    
    Args:
        z_dim: Dimension of the input noise vector. Defaults to 100.
        img_size: Size of the generated image (assumes square). Defaults to 28.
        channels: Number of output channels. Defaults to 1.
    """
    
    def __init__(self, z_dim: int = 100, img_size: int = 28, channels: int = 1) -> None:
        super(SpectralNormGenerator, self).__init__()
        self.z_dim = z_dim
        self.img_size = img_size
        self.channels = channels
        
        self.init_size = img_size // 4
        
        self.fc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(z_dim, 128 * self.init_size * self.init_size)),
            nn.BatchNorm1d(128 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        self.conv_blocks = nn.Sequential(
            nn.utils.spectral_norm(nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.utils.spectral_norm(nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1)),
            nn.Tanh()
        )
 
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass of the spectral norm generator."""
        out = self.fc(z)
        out = out.view(out.size(0), 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class SpectralNormDiscriminator(nn.Module):
    """Discriminator with spectral normalization for improved stability.
    
    Args:
        img_size: Size of the input image (assumes square). Defaults to 28.
        channels: Number of input channels. Defaults to 1.
    """
    
    def __init__(self, img_size: int = 28, channels: int = 1) -> None:
        super(SpectralNormDiscriminator, self).__init__()
        self.img_size = img_size
        self.channels = channels
        
        def discriminator_block(in_filters: int, out_filters: int, bn: bool = True) -> nn.Module:
            """Create a spectral norm discriminator block."""
            block = [
                nn.utils.spectral_norm(nn.Conv2d(in_filters, out_filters, 3, 2, 1)), 
                nn.LeakyReLU(0.2, inplace=True)
            ]
            if bn:
                block.append(nn.BatchNorm2d(out_filters, 0.8))
            return nn.Sequential(*block)
        
        self.model = nn.Sequential(
            *discriminator_block(channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128),
        )
        
        ds_size = img_size // 2**4
        self.adv_layer = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(128 * ds_size**2, 1)), 
            nn.Sigmoid()
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the spectral norm discriminator."""
        out = self.model(x)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity


class DCGenerator(nn.Module):
    """Deep Convolutional Generator for higher resolution images.
    
    Args:
        z_dim: Dimension of the input noise vector. Defaults to 100.
        img_size: Size of the generated image (assumes square). Defaults to 64.
        channels: Number of output channels. Defaults to 3.
    """
    
    def __init__(self, z_dim: int = 100, img_size: int = 64, channels: int = 3) -> None:
        super(DCGenerator, self).__init__()
        self.z_dim = z_dim
        self.img_size = img_size
        self.channels = channels
        
        # Calculate the initial size
        self.init_size = img_size // 4
        
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 512 * self.init_size * self.init_size),
            nn.BatchNorm1d(512 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, channels, 3, stride=1, padding=1),
            nn.Tanh()
        )
        
        self._initialize_weights()
 
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass of the DC generator."""
        out = self.fc(z)
        out = out.view(out.size(0), 512, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img


class DCDiscriminator(nn.Module):
    """Deep Convolutional Discriminator for higher resolution images.
    
    Args:
        img_size: Size of the input image (assumes square). Defaults to 64.
        channels: Number of input channels. Defaults to 3.
    """
    
    def __init__(self, img_size: int = 64, channels: int = 3) -> None:
        super(DCDiscriminator, self).__init__()
        self.img_size = img_size
        self.channels = channels
        
        def discriminator_block(in_filters: int, out_filters: int, bn: bool = True) -> nn.Module:
            """Create a discriminator block."""
            block = [nn.Conv2d(in_filters, out_filters, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
            if bn:
                block.append(nn.BatchNorm2d(out_filters, 0.8))
            return nn.Sequential(*block)
        
        self.model = nn.Sequential(
            *discriminator_block(channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128),
        )
        
        ds_size = img_size // 2**4
        self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size**2, 1), nn.Sigmoid())
        
        self._initialize_weights()
 
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the DC discriminator."""
        out = self.model(x)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity
