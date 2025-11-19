from cityscapes_dataset import CityscapesDataset
from discriminator import Discriminator
from generator import Generator
from pix2pix import Pix2Pix

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.optim as optim

from datetime import datetime
import os
import time
import matplotlib.pyplot as plt
from tqdm.auto import tqdm


# ===========================
# TRAINING FUNCTIONS
# ===========================
def train_pix2pix(pix2pix_model, train_loader, val_loader, epochs, lambda_l1, display_interval):
    start_time = time.time()
    train_g_losses, train_d_losses = [], []
    val_g_losses, val_d_losses = [], []

    for epoch in range(epochs):

        pix2pix_model.train()
        train_g_loss, train_d_loss = 0.0, 0.0

        for idx, (segmented_images, real_images) in enumerate(
            tqdm(train_loader, desc=f"Training {epoch+1}/{epochs}")
        ):
            segmented_images = segmented_images.to(device)
            real_images = real_images.to(device)

            # Train Discriminator
            d_optimizer.zero_grad()
            fake_images = pix2pix_model.generator(segmented_images)
            real_output = pix2pix_model.discriminator(segmented_images, real_images)
            fake_output = pix2pix_model.discriminator(segmented_images, fake_images.detach())
            d_loss = pix2pix_model.discriminator_loss(real_output, fake_output)
            d_loss.backward()
            d_optimizer.step()

            # Train Generator
            g_optimizer.zero_grad()
            fake_images = pix2pix_model.generator(segmented_images)
            fake_output = pix2pix_model.discriminator(segmented_images, fake_images)
            g_loss = pix2pix_model.generator_loss(fake_output, fake_images, real_images, lambda_l1)
            g_loss.backward()
            g_optimizer.step()

            train_d_loss += d_loss.item()
            train_g_loss += g_loss.item()

        train_d_losses.append(train_d_loss / len(train_loader))
        train_g_losses.append(train_g_loss / len(train_loader))

        # Validation
        pix2pix_model.eval()
        val_g_loss, val_d_loss = 0.0, 0.0

        with torch.no_grad():
            for segmented_images, real_images in tqdm(val_loader, desc=f"Validating {epoch+1}/{epochs}"):
                segmented_images = segmented_images.to(device)
                real_images = real_images.to(device)

                fake_images = pix2pix_model.generator(segmented_images)
                real_output = pix2pix_model.discriminator(segmented_images, real_images)
                fake_output = pix2pix_model.discriminator(segmented_images, fake_images)

                d_loss = pix2pix_model.discriminator_loss(real_output, fake_output)
                g_loss = pix2pix_model.generator_loss(fake_output, fake_images, real_images, lambda_l1)

                val_d_loss += d_loss.item()
                val_g_loss += g_loss.item()

        val_d_losses.append(val_d_loss / len(val_loader))
        val_g_losses.append(val_g_loss / len(val_loader))

        train_label = (
            f"Epoch {epoch + 1}/{epochs} | "
            f"G Train Loss: {train_g_losses[-1]:.4f} | "
            f"D Train Loss: {train_d_losses[-1]:.4f} | "
        )
        val_label = (
            f"Epoch {epoch + 1}/{epochs} | "
            f"G Val Loss: {val_g_losses[-1]:.4f} | "
            f"D Val Loss: {val_d_losses[-1]:.4f}"
        )

        with open("metrics/train_metrics.txt", "a") as f:
            f.write(f"{datetime.now()} - {train_label}\n")
        
        with open("metrics/val_metrics.txt", "a") as f:
            f.write(f"{datetime.now()} - {val_label}\n")

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"G Train Loss: {train_g_losses[-1]:.4f} | "
            f"D Train Loss: {train_d_losses[-1]:.4f} | "
            f"G Val Loss: {val_g_losses[-1]:.4f} | "
            f"D Val Loss: {val_d_losses[-1]:.4f}"
        )

        if (epoch + 1) % display_interval == 0 or (epoch + 1) == epochs:
            display_generated_samples(pix2pix_model, train_loader, num_samples=3, epoch=epoch + 1, save=True)

    print(f"Training Completed in {time.time() - start_time:.2f} seconds.")
    return train_g_losses, train_d_losses, val_g_losses, val_d_losses

# Plotting Discriminator and Generator Cost Function Losses
def plot_losses(g_losses, d_losses, title="Loss Analysis:"):
    plt.figure(figsize=(10, 5))
    plt.suptitle(title, fontsize=16)

    plt.plot(range(1, len(g_losses) + 1), g_losses, label="Generator Loss")
    plt.plot(range(1, len(d_losses) + 1), d_losses, label="Discriminator Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Generator and Discriminator Loss Over Epochs")
    plt.legend()
    plt.show()


def display_generated_samples(model, loader, num_samples=10, title="Generated Samples", epoch=0, save=False):
    model.eval()
    with torch.no_grad():
        segmented_images, real_images = next(iter(loader))
        segmented_images = segmented_images[:num_samples].to(device)
        real_images = real_images[:num_samples].to(device)

        fake_images = model.generator(segmented_images)

        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
        fig.suptitle(title, fontsize=16)

        for i in range(num_samples):
            axes[i, 0].imshow((segmented_images[i].permute(1, 2, 0).cpu().numpy() + 1) / 2)
            axes[i, 0].set_title("Input")
            axes[i, 0].axis("off")

            axes[i, 1].imshow((real_images[i].permute(1, 2, 0).cpu().numpy() + 1) / 2)
            axes[i, 1].set_title("Target")
            axes[i, 1].axis("off")

            axes[i, 2].imshow((fake_images[i].permute(1, 2, 0).cpu().numpy() + 1) / 2)
            axes[i, 2].set_title("Generated")
            axes[i, 2].axis("off")

        plt.tight_layout()
        if save:
            plt.savefig(f"metrics/train_epoch_{epoch}.png")


# ===========================
# MAIN EXECUTION
# ===========================
if __name__ == "__main__":
    torch.manual_seed(42)

    global device, g_optimizer, d_optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Current device: {device}")

    # Data
    SIZE = 256
    batch_size = 8
    root_dir = os.path.join(os.getcwd(), "data")
    train_dir = os.path.join(root_dir, "train")
    val_dir = os.path.join(root_dir, "val")

    data_transforms = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = CityscapesDataset(train_dir, transform=data_transforms)
    val_dataset = CityscapesDataset(val_dir, transform=data_transforms)

    # IMPORTANT FOR WINDOWS:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    pix2pix = Pix2Pix(generator, discriminator).to(device)

    # Training Params
    num_epochs = 200
    learning_rate = 2e-4
    lambda_l1 = 100
    display_interval = 10

    g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # Start Training
    train_g_losses, train_d_losses, val_g_losses, val_d_losses = train_pix2pix(pix2pix, train_loader, val_loader, num_epochs, lambda_l1, display_interval)

    # Generating From 5 Samples Using Previous Function
    display_generated_samples(pix2pix, train_loader, num_samples=5, title="Generated Samples from Train Dataset\n\n\n\n")
    display_generated_samples(pix2pix, val_loader, num_samples=5, title="Generated Samples from Val Dataset\n\n\n\n")

    plot_losses(train_g_losses, train_d_losses, title="Training:")
    plot_losses(val_g_losses, val_d_losses, title="Validating:")