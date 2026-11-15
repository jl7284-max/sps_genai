import torch
import torch.nn.functional as F


def vae_loss_function(recon_x, x, mu, logvar):
    beta = 500

    BCE = F.binary_cross_entropy(
        recon_x,
        x,
        reduction="sum"
    )

    KLD = -0.5 * torch.sum(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    return beta * BCE + KLD


def train_vae_model(
    model,
    data_loader,
    criterion,
    optimizer,
    device="cpu",
    epochs=10
):
    model = model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0

        for inputs, _ in data_loader:
            inputs = inputs.to(device)

            optimizer.zero_grad()

            reconstruction, mu, logvar = model(inputs)

            loss = criterion(
                reconstruction,
                inputs,
                mu,
                logvar
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(data_loader)

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {average_loss:.4f}"
        )

    print("Finished Training")

    return model

def train_gan(
    model,
    data_loader,
    criterion=None,
    optimizer=None,
    device="cpu",
    epochs=10
):
    z_dim = 100
    lr = 5e-5
    n_critic = 5
    clip_value = 0.01

    generator = model.generator.to(device)
    critic = model.critic.to(device)

    opt_gen = torch.optim.RMSprop(
        generator.parameters(),
        lr=lr
    )

    opt_critic = torch.optim.RMSprop(
        critic.parameters(),
        lr=lr
    )

    generator.train()
    critic.train()

    for epoch in range(epochs):
        total_critic_loss = 0.0
        total_generator_loss = 0.0

        for real, _ in data_loader:
            real = real.to(device)

            batch_size = real.size(0)

            # -------------------------
            # Train Critic
            # -------------------------
            for _ in range(n_critic):
                noise = torch.randn(
                    batch_size,
                    z_dim,
                    1,
                    1,
                    device=device
                )

                fake = generator(noise).detach()

                critic_real = critic(real).mean()
                critic_fake = critic(fake).mean()

                loss_critic = -(
                    critic_real - critic_fake
                )

                opt_critic.zero_grad()
                loss_critic.backward()
                opt_critic.step()

                # Weight clipping
                for p in critic.parameters():
                    p.data.clamp_(
                        -clip_value,
                        clip_value
                    )

            # -------------------------
            # Train Generator
            # -------------------------
            noise = torch.randn(
                batch_size,
                z_dim,
                1,
                1,
                device=device
            )

            fake = generator(noise)

            loss_gen = -critic(fake).mean()

            opt_gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            total_critic_loss += loss_critic.item()
            total_generator_loss += loss_gen.item()

        avg_critic_loss = (
            total_critic_loss / len(data_loader)
        )

        avg_generator_loss = (
            total_generator_loss / len(data_loader)
        )

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Critic Loss: {avg_critic_loss:.4f}, "
            f"Generator Loss: {avg_generator_loss:.4f}"
        )

    print("Finished GAN Training")

    return model

def train_diffusion(
    model,
    data_loader,
    criterion,
    optimizer,
    device="cpu",
    epochs=10
):
    model = model.to(device)

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0

        for images, _ in data_loader:
            images = images.to(device)

            loss = model.train_step(
                images,
                optimizer,
                criterion
            )

            running_loss += loss

        average_loss = (
            running_loss
            / len(data_loader)
        )

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {average_loss:.4f}"
        )

    print("Finished Diffusion Training")

    return model

def train_energy(
    model,
    data_loader,
    optimizer,
    device="cpu",
    epochs=1,
    sample_steps=20,
    step_size=10.0,
    noise_std=0.005
):
    from helper_lib.generator import generate_energy_samples

    model = model.to(device)

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0

        for images, _ in data_loader:
            images = images.to(device)

            # Add a small amount of noise to real images
            real_images = images + (
                torch.randn_like(images)
                * noise_std
            )

            real_images = real_images.clamp(
                -1.0,
                1.0
            )

            # Generate fake images with Langevin sampling
            fake_images = generate_energy_samples(
                model=model,
                device=device,
                num_samples=images.size(0),
                image_size=64,
                steps=sample_steps,
                step_size=step_size,
                noise_std=noise_std
            )

            # Turn model parameter gradients back on
            model.train()

            optimizer.zero_grad()

            real_out = model(
                real_images
            )

            fake_out = model(
                fake_images.detach()
            )

            cdiv_loss = (
                real_out.mean()
               - fake_out.mean()
            )

            alpha = 0.1

            reg_loss = alpha * (
                real_out.pow(2).mean()
                + fake_out.pow(2).mean()
            )

            loss = (
                cdiv_loss
               + reg_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
               model.parameters(),
               max_norm=0.1
            )

            optimizer.step()

            running_loss += loss.item()

        average_loss = (
            running_loss
            / len(data_loader)
        )

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {average_loss:.4f}"
        )

    print(
        "Finished Energy Model Training"
    )

    return model