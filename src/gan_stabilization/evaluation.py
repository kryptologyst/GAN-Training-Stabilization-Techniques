"""Evaluation metrics for GAN models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from sklearn.metrics import precision_recall_curve, roc_auc_score
from scipy.spatial.distance import cdist
from scipy.stats import entropy

logger = logging.getLogger(__name__)


class InceptionScore:
    """Inception Score (IS) metric for GAN evaluation."""
    
    def __init__(self, device: torch.device = None) -> None:
        self.device = device or torch.device('cpu')
        self._load_inception_model()
    
    def _load_inception_model(self) -> None:
        """Load pre-trained Inception model."""
        from torchvision.models import inception_v3
        
        self.inception_model = inception_v3(
            pretrained=True, 
            transform_input=False
        ).to(self.device)
        self.inception_model.eval()
        
        # Remove the final classification layer
        self.inception_model.fc = nn.Identity()
    
    def _get_features(self, images: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """Extract features from images using Inception model."""
        features = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                
                # Resize to 299x299 for Inception
                if batch.size(-1) != 299:
                    batch = F.interpolate(
                        batch, size=(299, 299), 
                        mode='bilinear', align_corners=False
                    )
                
                # Ensure 3 channels
                if batch.size(1) == 1:
                    batch = batch.repeat(1, 3, 1, 1)
                
                # Normalize to [0, 1]
                batch = (batch + 1) / 2
                batch = torch.clamp(batch, 0, 1)
                
                # Extract features
                feat = self.inception_model(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute(self, images: torch.Tensor, batch_size: int = 32) -> Tuple[float, float]:
        """Compute Inception Score.
        
        Args:
            images: Generated images tensor.
            batch_size: Batch size for computation.
            
        Returns:
            Tuple of (mean_score, std_score).
        """
        features = self._get_features(images, batch_size)
        
        # Compute IS
        py = np.mean(features, axis=0)
        scores = []
        for feat in features:
            scores.append(np.sum(feat * np.log(feat / py)))
        
        scores = np.array(scores)
        mean_score = np.exp(np.mean(scores))
        std_score = np.std(scores)
        
        return mean_score, std_score


class FIDScore:
    """Fréchet Inception Distance (FID) metric for GAN evaluation."""
    
    def __init__(self, device: torch.device = None) -> None:
        self.device = device or torch.device('cpu')
        self._load_inception_model()
    
    def _load_inception_model(self) -> None:
        """Load pre-trained Inception model."""
        from torchvision.models import inception_v3
        
        self.inception_model = inception_v3(
            pretrained=True, 
            transform_input=False
        ).to(self.device)
        self.inception_model.eval()
        
        # Remove the final classification layer
        self.inception_model.fc = nn.Identity()
    
    def _get_features(self, images: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """Extract features from images using Inception model."""
        features = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                
                # Resize to 299x299 for Inception
                if batch.size(-1) != 299:
                    batch = F.interpolate(
                        batch, size=(299, 299), 
                        mode='bilinear', align_corners=False
                    )
                
                # Ensure 3 channels
                if batch.size(1) == 1:
                    batch = batch.repeat(1, 3, 1, 1)
                
                # Normalize to [0, 1]
                batch = (batch + 1) / 2
                batch = torch.clamp(batch, 0, 1)
                
                # Extract features
                feat = self.inception_model(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute(
        self, 
        real_images: torch.Tensor, 
        fake_images: torch.Tensor, 
        batch_size: int = 32
    ) -> float:
        """Compute FID score.
        
        Args:
            real_images: Real images tensor.
            fake_images: Generated images tensor.
            batch_size: Batch size for computation.
            
        Returns:
            FID score.
        """
        real_features = self._get_features(real_images, batch_size)
        fake_features = self._get_features(fake_images, batch_size)
        
        # Compute FID
        mu1, sigma1 = np.mean(real_features, axis=0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = np.mean(fake_features, axis=0), np.cov(fake_features, rowvar=False)
        
        diff = mu1 - mu2
        covmean, _ = self._sqrtm(sigma1.dot(sigma2))
        
        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * 1e-6
            covmean = self._sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
        return fid
    
    def _sqrtm(self, matrix: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Compute matrix square root."""
        from scipy.linalg import sqrtm
        return sqrtm(matrix, disp=False)


class PrecisionRecall:
    """Precision and Recall metrics for GAN evaluation."""
    
    def __init__(self, device: torch.device = None) -> None:
        self.device = device or torch.device('cpu')
        self._load_feature_extractor()
    
    def _load_feature_extractor(self) -> None:
        """Load feature extractor (VGG16)."""
        from torchvision.models import vgg16
        
        self.feature_extractor = vgg16(pretrained=True).features.to(self.device)
        self.feature_extractor.eval()
        
        # Freeze parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def _get_features(self, images: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """Extract features from images."""
        features = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                
                # Resize to 224x224 for VGG
                if batch.size(-1) != 224:
                    batch = F.interpolate(
                        batch, size=(224, 224), 
                        mode='bilinear', align_corners=False
                    )
                
                # Ensure 3 channels
                if batch.size(1) == 1:
                    batch = batch.repeat(1, 3, 1, 1)
                
                # Normalize to [0, 1]
                batch = (batch + 1) / 2
                batch = torch.clamp(batch, 0, 1)
                
                # Extract features
                feat = self.feature_extractor(batch)
                feat = feat.view(feat.size(0), -1)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute(
        self, 
        real_images: torch.Tensor, 
        fake_images: torch.Tensor, 
        batch_size: int = 32
    ) -> Tuple[float, float]:
        """Compute Precision and Recall.
        
        Args:
            real_images: Real images tensor.
            fake_images: Generated images tensor.
            batch_size: Batch size for computation.
            
        Returns:
            Tuple of (precision, recall).
        """
        real_features = self._get_features(real_images, batch_size)
        fake_features = self._get_features(fake_images, batch_size)
        
        # Compute pairwise distances
        real_distances = cdist(real_features, real_features, metric='euclidean')
        fake_distances = cdist(fake_features, fake_features, metric='euclidean')
        cross_distances = cdist(fake_features, real_features, metric='euclidean')
        
        # Compute precision
        precision = self._compute_precision(fake_distances, cross_distances)
        
        # Compute recall
        recall = self._compute_recall(real_distances, cross_distances)
        
        return precision, recall
    
    def _compute_precision(self, fake_distances: np.ndarray, cross_distances: np.ndarray) -> float:
        """Compute precision metric."""
        # For each fake image, find closest real image
        min_cross_distances = np.min(cross_distances, axis=1)
        
        # For each fake image, find closest other fake image
        fake_distances_no_self = fake_distances + np.eye(fake_distances.shape[0]) * 1e6
        min_fake_distances = np.min(fake_distances_no_self, axis=1)
        
        # Precision: fraction of fake images closer to real than to other fake
        precision = np.mean(min_cross_distances < min_fake_distances)
        return precision
    
    def _compute_recall(self, real_distances: np.ndarray, cross_distances: np.ndarray) -> float:
        """Compute recall metric."""
        # For each real image, find closest fake image
        min_cross_distances = np.min(cross_distances, axis=0)
        
        # For each real image, find closest other real image
        real_distances_no_self = real_distances + np.eye(real_distances.shape[0]) * 1e6
        min_real_distances = np.min(real_distances_no_self, axis=1)
        
        # Recall: fraction of real images closer to fake than to other real
        recall = np.mean(min_cross_distances < min_real_distances)
        return recall


class LPIPS:
    """Learned Perceptual Image Patch Similarity (LPIPS) metric."""
    
    def __init__(self, device: torch.device = None) -> None:
        self.device = device or torch.device('cpu')
        self._load_lpips_model()
    
    def _load_lpips_model(self) -> None:
        """Load LPIPS model."""
        try:
            import lpips
            self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
        except ImportError:
            logger.warning("LPIPS not available. Install with: pip install lpips")
            self.lpips_model = None
    
    def compute(
        self, 
        real_images: torch.Tensor, 
        fake_images: torch.Tensor
    ) -> float:
        """Compute LPIPS distance.
        
        Args:
            real_images: Real images tensor.
            fake_images: Generated images tensor.
            
        Returns:
            LPIPS distance.
        """
        if self.lpips_model is None:
            return 0.0
        
        # Ensure same number of images
        min_len = min(len(real_images), len(fake_images))
        real_images = real_images[:min_len]
        fake_images = fake_images[:min_len]
        
        # Normalize to [-1, 1] for LPIPS
        real_images = (real_images - 0.5) / 0.5
        fake_images = (fake_images - 0.5) / 0.5
        
        # Ensure 3 channels
        if real_images.size(1) == 1:
            real_images = real_images.repeat(1, 3, 1, 1)
        if fake_images.size(1) == 1:
            fake_images = fake_images.repeat(1, 3, 1, 1)
        
        with torch.no_grad():
            lpips_distance = self.lpips_model(real_images, fake_images)
        
        return lpips_distance.mean().item()


class GANEvaluator:
    """Comprehensive GAN evaluation using multiple metrics."""
    
    def __init__(self, device: torch.device = None) -> None:
        self.device = device or torch.device('cpu')
        self.is_metric = InceptionScore(device)
        self.fid_metric = FIDScore(device)
        self.pr_metric = PrecisionRecall(device)
        self.lpips_metric = LPIPS(device)
    
    def evaluate(
        self,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        batch_size: int = 32
    ) -> Dict[str, float]:
        """Evaluate GAN using multiple metrics.
        
        Args:
            real_images: Real images tensor.
            fake_images: Generated images tensor.
            batch_size: Batch size for computation.
            
        Returns:
            Dictionary of metric scores.
        """
        results = {}
        
        # Inception Score
        try:
            is_mean, is_std = self.is_metric.compute(fake_images, batch_size)
            results['inception_score_mean'] = is_mean
            results['inception_score_std'] = is_std
        except Exception as e:
            logger.warning(f"Failed to compute Inception Score: {e}")
            results['inception_score_mean'] = 0.0
            results['inception_score_std'] = 0.0
        
        # FID Score
        try:
            fid_score = self.fid_metric.compute(real_images, fake_images, batch_size)
            results['fid_score'] = fid_score
        except Exception as e:
            logger.warning(f"Failed to compute FID Score: {e}")
            results['fid_score'] = float('inf')
        
        # Precision and Recall
        try:
            precision, recall = self.pr_metric.compute(real_images, fake_images, batch_size)
            results['precision'] = precision
            results['recall'] = recall
        except Exception as e:
            logger.warning(f"Failed to compute Precision/Recall: {e}")
            results['precision'] = 0.0
            results['recall'] = 0.0
        
        # LPIPS
        try:
            lpips_score = self.lpips_metric.compute(real_images, fake_images)
            results['lpips'] = lpips_score
        except Exception as e:
            logger.warning(f"Failed to compute LPIPS: {e}")
            results['lpips'] = 0.0
        
        return results
    
    def evaluate_model(
        self,
        generator: nn.Module,
        real_images: torch.Tensor,
        num_samples: int = 1000,
        z_dim: int = 100,
        batch_size: int = 32
    ) -> Dict[str, float]:
        """Evaluate a generator model.
        
        Args:
            generator: Generator model.
            real_images: Real images for comparison.
            num_samples: Number of samples to generate.
            z_dim: Dimension of noise vector.
            batch_size: Batch size for generation.
            
        Returns:
            Dictionary of metric scores.
        """
        # Generate samples
        generator.eval()
        fake_images = []
        
        with torch.no_grad():
            for _ in range(0, num_samples, batch_size):
                current_batch_size = min(batch_size, num_samples - len(fake_images))
                z = torch.randn(current_batch_size, z_dim).to(self.device)
                fake_batch = generator(z)
                fake_images.append(fake_batch)
        
        fake_images = torch.cat(fake_images, dim=0)
        
        # Evaluate
        return self.evaluate(real_images, fake_images, batch_size)
