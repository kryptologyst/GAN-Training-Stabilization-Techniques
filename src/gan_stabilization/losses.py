"""Loss functions for GAN training with stabilization techniques."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from typing import Tuple, Optional


class GradientPenaltyLoss(nn.Module):
    """Gradient penalty loss for WGAN-GP.
    
    Args:
        lambda_gp: Weight of the gradient penalty. Defaults to 10.0.
    """
    
    def __init__(self, lambda_gp: float = 10.0) -> None:
        super(GradientPenaltyLoss, self).__init__()
        self.lambda_gp = lambda_gp
    
    def forward(
        self, 
        discriminator: nn.Module, 
        real_samples: torch.Tensor, 
        fake_samples: torch.Tensor,
        device: torch.device
    ) -> torch.Tensor:
        """Compute gradient penalty loss.
        
        Args:
            discriminator: The discriminator network.
            real_samples: Real image samples.
            fake_samples: Fake image samples from generator.
            device: Device to perform computation on.
            
        Returns:
            Gradient penalty loss tensor.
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
        return self.lambda_gp * gradient_penalty


class WassersteinLoss(nn.Module):
    """Wasserstein loss for GAN training.
    
    This loss is used with gradient penalty for WGAN-GP training.
    """
    
    def __init__(self) -> None:
        super(WassersteinLoss, self).__init__()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Wasserstein loss.
        
        Args:
            predictions: Model predictions.
            targets: Target values (1 for real, -1 for fake).
            
        Returns:
            Wasserstein loss tensor.
        """
        return -torch.mean(predictions * targets)


class HingeLoss(nn.Module):
    """Hinge loss for GAN training.
    
    This loss provides better gradients than standard BCE loss.
    """
    
    def __init__(self) -> None:
        super(HingeLoss, self).__init__()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute hinge loss.
        
        Args:
            predictions: Model predictions.
            targets: Target values (1 for real, -1 for fake).
            
        Returns:
            Hinge loss tensor.
        """
        return torch.mean(F.relu(1 - predictions * targets))


class R1PenaltyLoss(nn.Module):
    """R1 regularization penalty for discriminator.
    
    Args:
        lambda_r1: Weight of the R1 penalty. Defaults to 10.0.
    """
    
    def __init__(self, lambda_r1: float = 10.0) -> None:
        super(R1PenaltyLoss, self).__init__()
        self.lambda_r1 = lambda_r1
    
    def forward(
        self, 
        discriminator: nn.Module, 
        real_samples: torch.Tensor
    ) -> torch.Tensor:
        """Compute R1 penalty loss.
        
        Args:
            discriminator: The discriminator network.
            real_samples: Real image samples.
            
        Returns:
            R1 penalty loss tensor.
        """
        real_samples.requires_grad_(True)
        real_scores = discriminator(real_samples)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=real_scores.sum(),
            inputs=real_samples,
            create_graph=True,
            retain_graph=True,
        )[0]
        
        # Compute R1 penalty
        r1_penalty = gradients.square().sum(dim=[1, 2, 3]).mean()
        return self.lambda_r1 * r1_penalty


class R2PenaltyLoss(nn.Module):
    """R2 regularization penalty for discriminator.
    
    Args:
        lambda_r2: Weight of the R2 penalty. Defaults to 10.0.
    """
    
    def __init__(self, lambda_r2: float = 10.0) -> None:
        super(R2PenaltyLoss, self).__init__()
        self.lambda_r2 = lambda_r2
    
    def forward(
        self, 
        discriminator: nn.Module, 
        fake_samples: torch.Tensor
    ) -> torch.Tensor:
        """Compute R2 penalty loss.
        
        Args:
            discriminator: The discriminator network.
            fake_samples: Fake image samples from generator.
            
        Returns:
            R2 penalty loss tensor.
        """
        fake_samples.requires_grad_(True)
        fake_scores = discriminator(fake_samples)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=fake_scores.sum(),
            inputs=fake_samples,
            create_graph=True,
            retain_graph=True,
        )[0]
        
        # Compute R2 penalty
        r2_penalty = gradients.square().sum(dim=[1, 2, 3]).mean()
        return self.lambda_r2 * r2_penalty


class LabelSmoothingLoss(nn.Module):
    """Label smoothing loss for GAN training.
    
    Args:
        smoothing: Label smoothing factor. Defaults to 0.1.
    """
    
    def __init__(self, smoothing: float = 0.1) -> None:
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label smoothing loss.
        
        Args:
            predictions: Model predictions.
            targets: Target values (0 or 1).
            
        Returns:
            Label smoothing loss tensor.
        """
        # Apply label smoothing
        smoothed_targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy(predictions, smoothed_targets)


class FeatureMatchingLoss(nn.Module):
    """Feature matching loss for generator training.
    
    This loss encourages the generator to produce features that match
    the statistics of real data features.
    """
    
    def __init__(self) -> None:
        super(FeatureMatchingLoss, self).__init__()
    
    def forward(
        self, 
        real_features: torch.Tensor, 
        fake_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute feature matching loss.
        
        Args:
            real_features: Features from real images.
            fake_features: Features from fake images.
            
        Returns:
            Feature matching loss tensor.
        """
        return F.mse_loss(fake_features, real_features)


class PerceptualLoss(nn.Module):
    """Perceptual loss using pre-trained VGG features.
    
    Args:
        feature_layers: List of VGG layers to use for features. Defaults to [3, 8, 15].
        weights: Weights for each feature layer. Defaults to [1.0, 1.0, 1.0].
    """
    
    def __init__(
        self, 
        feature_layers: list = [3, 8, 15], 
        weights: list = [1.0, 1.0, 1.0]
    ) -> None:
        super(PerceptualLoss, self).__init__()
        self.feature_layers = feature_layers
        self.weights = weights
        
        # Load pre-trained VGG16
        vgg = torchvision.models.vgg16(pretrained=True).features
        self.vgg_layers = nn.ModuleList()
        
        for i in range(max(feature_layers) + 1):
            self.vgg_layers.append(vgg[i])
        
        # Freeze VGG parameters
        for param in self.vgg_layers.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss.
        
        Args:
            x: First image tensor.
            y: Second image tensor.
            
        Returns:
            Perceptual loss tensor.
        """
        # Ensure input has 3 channels for VGG
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.size(1) == 1:
            y = y.repeat(1, 3, 1, 1)
        
        # Resize to 224x224 for VGG
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        y = F.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Extract features
        x_features = []
        y_features = []
        
        for i, layer in enumerate(self.vgg_layers):
            x = layer(x)
            y = layer(y)
            
            if i in self.feature_layers:
                x_features.append(x)
                y_features.append(y)
        
        # Compute perceptual loss
        loss = 0.0
        for x_feat, y_feat, weight in zip(x_features, y_features, self.weights):
            loss += weight * F.mse_loss(x_feat, y_feat)
        
        return loss


class ConsistencyLoss(nn.Module):
    """Consistency loss for data augmentation.
    
    This loss encourages the discriminator to be consistent across
    different augmentations of the same image.
    """
    
    def __init__(self) -> None:
        super(ConsistencyLoss, self).__init__()
    
    def forward(
        self, 
        pred1: torch.Tensor, 
        pred2: torch.Tensor
    ) -> torch.Tensor:
        """Compute consistency loss.
        
        Args:
            pred1: Predictions for first augmentation.
            pred2: Predictions for second augmentation.
            
        Returns:
            Consistency loss tensor.
        """
        return F.mse_loss(pred1, pred2)
