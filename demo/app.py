#!/usr/bin/env python3
"""Streamlit demo for GAN model."""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from typing import Tuple
import io
import base64

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gan_stabilization.models import (
    Generator, Discriminator, SpectralNormGenerator, SpectralNormDiscriminator,
    DCGenerator, DCDiscriminator
)
from gan_stabilization.utils import get_device, load_checkpoint, generate_samples, save_image_grid

# Page config
st.set_page_config(
    page_title="GAN Stabilization Demo",
    page_icon="🎨",
    layout="wide"
)

# Title
st.title("🎨 GAN Training Stabilization Techniques Demo")
st.markdown("Generate images using various GAN stabilization techniques")

# Sidebar
st.sidebar.title("Model Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Model Type",
    ["Basic GAN", "Spectral Norm GAN", "DCGAN"]
)

# Dataset selection
dataset = st.sidebar.selectbox(
    "Dataset",
    ["MNIST", "Fashion-MNIST", "CIFAR-10"]
)

# Model configuration
if dataset == "MNIST":
    img_size = 28
    channels = 1
elif dataset == "Fashion-MNIST":
    img_size = 28
    channels = 1
elif dataset == "CIFAR-10":
    img_size = 32
    channels = 3

z_dim = st.sidebar.slider("Noise Dimension", 50, 200, 100)

# Generation parameters
st.sidebar.title("Generation Parameters")
num_samples = st.sidebar.slider("Number of Samples", 1, 64, 16)
seed = st.sidebar.number_input("Random Seed", value=42, min_value=0, max_value=10000)

# Load model function
@st.cache_resource
def load_model(model_type: str, img_size: int, channels: int, z_dim: int):
    """Load the specified model."""
    device = get_device()
    
    if model_type == "Basic GAN":
        generator = Generator(z_dim=z_dim, img_size=img_size, channels=channels)
        discriminator = Discriminator(img_size=img_size, channels=channels)
    elif model_type == "Spectral Norm GAN":
        generator = SpectralNormGenerator(z_dim=z_dim, img_size=img_size, channels=channels)
        discriminator = SpectralNormDiscriminator(img_size=img_size, channels=channels)
    elif model_type == "DCGAN":
        generator = DCGenerator(z_dim=z_dim, img_size=img_size, channels=channels)
        discriminator = DCDiscriminator(img_size=img_size, channels=channels)
    
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    
    return generator, discriminator, device

# Load model
generator, discriminator, device = load_model(model_type, img_size, channels, z_dim)

# Checkpoint upload
st.sidebar.title("Model Checkpoint")
uploaded_file = st.sidebar.file_uploader(
    "Upload model checkpoint (.pth file)",
    type=['pth']
)

if uploaded_file is not None:
    # Save uploaded file temporarily
    temp_path = Path("temp_checkpoint.pth")
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    try:
        # Load checkpoint
        optimizer_g = torch.optim.Adam(generator.parameters())
        optimizer_d = torch.optim.Adam(discriminator.parameters())
        
        checkpoint = load_checkpoint(
            filepath=str(temp_path),
            generator=generator,
            discriminator=discriminator,
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d
        )
        
        st.sidebar.success(f"Model loaded from epoch {checkpoint['epoch']}")
        
        # Clean up temp file
        temp_path.unlink()
        
    except Exception as e:
        st.sidebar.error(f"Error loading checkpoint: {e}")
        temp_path.unlink()

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Generated Samples")
    
    # Generate button
    if st.button("Generate Samples", type="primary"):
        # Set seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Generate samples
        with st.spinner("Generating samples..."):
            generator.eval()
            with torch.no_grad():
                z = torch.randn(num_samples, z_dim).to(device)
                samples = generator(z)
                samples = samples.cpu()
        
        # Display samples
        if channels == 1:
            # Grayscale images
            fig, axes = plt.subplots(
                int(np.ceil(num_samples / 8)), 8,
                figsize=(12, int(np.ceil(num_samples / 8)) * 1.5)
            )
            if num_samples == 1:
                axes = [axes]
            elif int(np.ceil(num_samples / 8)) == 1:
                axes = [axes]
            else:
                axes = axes.flatten()
            
            for i in range(num_samples):
                if int(np.ceil(num_samples / 8)) == 1:
                    ax = axes[i]
                else:
                    ax = axes[i]
                ax.imshow(samples[i].squeeze(), cmap='gray')
                ax.axis('off')
            
            # Hide unused subplots
            for i in range(num_samples, len(axes)):
                axes[i].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
        else:
            # Color images
            fig, axes = plt.subplots(
                int(np.ceil(num_samples / 8)), 8,
                figsize=(12, int(np.ceil(num_samples / 8)) * 1.5)
            )
            if num_samples == 1:
                axes = [axes]
            elif int(np.ceil(num_samples / 8)) == 1:
                axes = [axes]
            else:
                axes = axes.flatten()
            
            for i in range(num_samples):
                if int(np.ceil(num_samples / 8)) == 1:
                    ax = axes[i]
                else:
                    ax = axes[i]
                # Convert from [-1, 1] to [0, 1]
                img = (samples[i] + 1) / 2
                img = img.permute(1, 2, 0)
                ax.imshow(img)
                ax.axis('off')
            
            # Hide unused subplots
            for i in range(num_samples, len(axes)):
                axes[i].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)

with col2:
    st.subheader("Model Information")
    
    # Model details
    st.info(f"**Model Type:** {model_type}")
    st.info(f"**Dataset:** {dataset}")
    st.info(f"**Image Size:** {img_size}x{img_size}")
    st.info(f"**Channels:** {channels}")
    st.info(f"**Noise Dimension:** {z_dim}")
    
    # Model statistics
    st.subheader("Model Statistics")
    total_params = sum(p.numel() for p in generator.parameters())
    st.metric("Generator Parameters", f"{total_params:,}")
    
    total_params = sum(p.numel() for p in discriminator.parameters())
    st.metric("Discriminator Parameters", f"{total_params:,}")
    
    # Stabilization techniques
    st.subheader("Stabilization Techniques")
    if model_type == "Basic GAN":
        st.write("• Standard GAN training")
        st.write("• Binary Cross Entropy loss")
    elif model_type == "Spectral Norm GAN":
        st.write("• Spectral normalization")
        st.write("• Improved gradient flow")
        st.write("• Better training stability")
    elif model_type == "DCGAN":
        st.write("• Deep convolutional architecture")
        st.write("• Batch normalization")
        st.write("• Leaky ReLU activations")

# Interpolation section
st.subheader("Latent Space Interpolation")
st.markdown("Generate smooth transitions between two random points in the latent space")

if st.button("Generate Interpolation"):
    # Set seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Generate interpolation
    with st.spinner("Generating interpolation..."):
        generator.eval()
        with torch.no_grad():
            # Two random points
            z1 = torch.randn(1, z_dim).to(device)
            z2 = torch.randn(1, z_dim).to(device)
            
            # Interpolate
            interpolated_samples = []
            for alpha in torch.linspace(0, 1, 10):
                z_interp = (1 - alpha) * z1 + alpha * z2
                img = generator(z_interp)
                interpolated_samples.append(img.cpu())
            
            interpolated_samples = torch.cat(interpolated_samples, dim=0)
    
    # Display interpolation
    if channels == 1:
        fig, axes = plt.subplots(1, 10, figsize=(15, 2))
        for i in range(10):
            axes[i].imshow(interpolated_samples[i].squeeze(), cmap='gray')
            axes[i].axis('off')
            axes[i].set_title(f"α={i/9:.1f}")
    else:
        fig, axes = plt.subplots(1, 10, figsize=(15, 2))
        for i in range(10):
            img = (interpolated_samples[i] + 1) / 2
            img = img.permute(1, 2, 0)
            axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(f"α={i/9:.1f}")
    
    plt.tight_layout()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**GAN Training Stabilization Techniques** - A comprehensive implementation of various GAN stabilization methods")
st.markdown("Built with PyTorch, Streamlit, and modern ML practices")
