"""Data loading and preprocessing utilities."""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from typing import Tuple, Optional, Dict, Any
import numpy as np
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class MNISTDataset(Dataset):
    """MNIST dataset with custom transforms."""
    
    def __init__(
        self,
        root: str = './data',
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = True
    ) -> None:
        self.dataset = datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=transform
        )
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]


class FashionMNISTDataset(Dataset):
    """Fashion-MNIST dataset with custom transforms."""
    
    def __init__(
        self,
        root: str = './data',
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = True
    ) -> None:
        self.dataset = datasets.FashionMNIST(
            root=root,
            train=train,
            download=download,
            transform=transform
        )
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]


class CIFAR10Dataset(Dataset):
    """CIFAR-10 dataset with custom transforms."""
    
    def __init__(
        self,
        root: str = './data',
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = True
    ) -> None:
        self.dataset = datasets.CIFAR10(
            root=root,
            train=train,
            download=download,
            transform=transform
        )
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]


class CelebADataset(Dataset):
    """CelebA dataset with custom transforms."""
    
    def __init__(
        self,
        root: str = './data',
        split: str = 'train',
        transform: Optional[transforms.Compose] = None,
        download: bool = True
    ) -> None:
        self.dataset = datasets.CelebA(
            root=root,
            split=split,
            download=download,
            transform=transform
        )
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]


class SyntheticDataset(Dataset):
    """Synthetic dataset for testing purposes."""
    
    def __init__(
        self,
        num_samples: int = 10000,
        img_size: int = 28,
        channels: int = 1,
        transform: Optional[transforms.Compose] = None
    ) -> None:
        self.num_samples = num_samples
        self.img_size = img_size
        self.channels = channels
        self.transform = transform
        
        # Generate synthetic data
        self.data = self._generate_data()
    
    def _generate_data(self) -> torch.Tensor:
        """Generate synthetic data."""
        # Create simple geometric patterns
        data = []
        for _ in range(self.num_samples):
            # Random geometric shape
            img = torch.zeros(self.channels, self.img_size, self.img_size)
            
            # Random circle
            center_x = torch.randint(5, self.img_size - 5, (1,)).item()
            center_y = torch.randint(5, self.img_size - 5, (1,)).item()
            radius = torch.randint(3, 8, (1,)).item()
            
            y, x = torch.meshgrid(torch.arange(self.img_size), torch.arange(self.img_size), indexing='ij')
            mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2
            img[0, mask] = 1.0
            
            data.append(img)
        
        return torch.stack(data)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.data[idx]
        if self.transform:
            img = self.transform(img)
        return img, 0  # Dummy label


def get_transforms(
    dataset_name: str,
    img_size: int = 28,
    channels: int = 1,
    normalize: bool = True,
    augment: bool = False
) -> transforms.Compose:
    """Get appropriate transforms for dataset.
    
    Args:
        dataset_name: Name of the dataset.
        img_size: Target image size.
        channels: Number of channels.
        normalize: Whether to normalize images.
        augment: Whether to apply data augmentation.
        
    Returns:
        Compose transform.
    """
    transform_list = []
    
    # Resize if needed
    if dataset_name in ['celeba']:
        transform_list.append(transforms.Resize((img_size, img_size)))
    
    # Data augmentation
    if augment:
        if dataset_name in ['cifar10', 'celeba']:
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1)
            ])
        else:
            transform_list.extend([
                transforms.RandomRotation(degrees=10),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1))
            ])
    
    # Convert to tensor
    transform_list.append(transforms.ToTensor())
    
    # Normalize
    if normalize:
        if dataset_name == 'cifar10':
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        elif dataset_name == 'celeba':
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        else:
            transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    
    return transforms.Compose(transform_list)


def get_albumentations_transforms(
    img_size: int = 28,
    channels: int = 1,
    augment: bool = False
) -> A.Compose:
    """Get Albumentations transforms for data augmentation.
    
    Args:
        img_size: Target image size.
        channels: Number of channels.
        augment: Whether to apply data augmentation.
        
    Returns:
        Albumentations compose transform.
    """
    transform_list = []
    
    # Resize
    transform_list.append(A.Resize(img_size, img_size))
    
    # Data augmentation
    if augment:
        transform_list.extend([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3)
        ])
    
    # Normalize and convert to tensor
    if channels == 1:
        transform_list.extend([
            A.Normalize(mean=[0.5], std=[0.5]),
            ToTensorV2()
        ])
    else:
        transform_list.extend([
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2()
        ])
    
    return A.Compose(transform_list)


def create_dataloader(
    dataset_name: str,
    batch_size: int = 64,
    train: bool = True,
    img_size: int = 28,
    channels: int = 1,
    augment: bool = False,
    num_workers: int = 4,
    root: str = './data'
) -> DataLoader:
    """Create a dataloader for the specified dataset.
    
    Args:
        dataset_name: Name of the dataset.
        batch_size: Batch size.
        train: Whether to use training split.
        img_size: Target image size.
        channels: Number of channels.
        augment: Whether to apply data augmentation.
        num_workers: Number of worker processes.
        root: Root directory for data.
        
    Returns:
        DataLoader instance.
    """
    # Get transforms
    transform = get_transforms(
        dataset_name=dataset_name,
        img_size=img_size,
        channels=channels,
        normalize=True,
        augment=augment
    )
    
    # Create dataset
    if dataset_name == 'mnist':
        dataset = MNISTDataset(root=root, train=train, transform=transform)
    elif dataset_name == 'fashion_mnist':
        dataset = FashionMNISTDataset(root=root, train=train, transform=transform)
    elif dataset_name == 'cifar10':
        dataset = CIFAR10Dataset(root=root, train=train, transform=transform)
    elif dataset_name == 'celeba':
        split = 'train' if train else 'test'
        dataset = CelebADataset(root=root, split=split, transform=transform)
    elif dataset_name == 'synthetic':
        dataset = SyntheticDataset(
            num_samples=10000 if train else 2000,
            img_size=img_size,
            channels=channels,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader


def get_dataset_info(dataset_name: str) -> Dict[str, Any]:
    """Get information about the dataset.
    
    Args:
        dataset_name: Name of the dataset.
        
    Returns:
        Dictionary with dataset information.
    """
    info = {
        'mnist': {
            'num_classes': 10,
            'img_size': 28,
            'channels': 1,
            'train_size': 60000,
            'test_size': 10000,
            'description': 'Handwritten digits'
        },
        'fashion_mnist': {
            'num_classes': 10,
            'img_size': 28,
            'channels': 1,
            'train_size': 60000,
            'test_size': 10000,
            'description': 'Fashion items'
        },
        'cifar10': {
            'num_classes': 10,
            'img_size': 32,
            'channels': 3,
            'train_size': 50000,
            'test_size': 10000,
            'description': 'Natural images'
        },
        'celeba': {
            'num_classes': 2,
            'img_size': 64,
            'channels': 3,
            'train_size': 162770,
            'test_size': 19962,
            'description': 'Celebrity faces'
        },
        'synthetic': {
            'num_classes': 1,
            'img_size': 28,
            'channels': 1,
            'train_size': 10000,
            'test_size': 2000,
            'description': 'Synthetic geometric patterns'
        }
    }
    
    return info.get(dataset_name, {})
