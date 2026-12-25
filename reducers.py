
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# 通用工具
# ============================================================

def prepare_batch(sequences, device):
    """
    sequences:
        list of [T, D]

    Returns:
        x:      [B, T, D]
        mask:   [B, T]
        lengths:[B]
    """

    lengths = torch.tensor(
        [len(x) for x in sequences],
        dtype=torch.long,
        device=device,
    )

    max_len = int(lengths.max())

    dim = sequences[0].shape[-1]

    x = torch.zeros(
        len(sequences),
        max_len,
        dim,
        dtype=torch.float32,
        device=device,
    )

    mask = torch.zeros(
        len(sequences),
        max_len,
        dtype=torch.float32,
        device=device,
    )

    for i, seq in enumerate(sequences):
        seq = torch.as_tensor(
            seq,
            dtype=torch.float32,
            device=device,
        )

        T = len(seq)

        x[i, :T] = seq
        mask[i, :T] = 1.0

    return x, mask, lengths


def gaussian_kl(
    q_mu,
    q_logvar,
    p_mu,
    p_logvar,
):
    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar)

    return 0.5 * (
        p_logvar
        - q_logvar
        + (q_var + (q_mu - p_mu).pow(2)) / p_var
        - 1.0
    ).sum(dim=-1)


def sample_gaussian(mu, logvar):
    return mu + torch.exp(
        0.5 * logvar
    ) * torch.randn_like(mu)


# ============================================================
# 1. LFADS
# ============================================================

class LFADS(nn.Module):
    """
    Continuous-observation LFADS.

    Components:
        Bidirectional encoder
        Initial-condition posterior
        Controller
        Inferred inputs
        Autoregressive input prior
        Recurrent generator
        Low-dimensional factors
        Gaussian observation model
    """

    def __init__(
        self,
        input_dim=1024,
        factor_dim=8,
        generator_dim=128,
        controller_dim=128,
        input_dim_latent=16,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.factor_dim = factor_dim
        self.generator_dim = generator_dim
        self.input_dim_latent = input_dim_latent

        # Bidirectional encoder
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=controller_dim,
            batch_first=True,
            bidirectional=True,
        )

        encoder_dim = controller_dim * 2

        # Initial generator state posterior
        self.initial_encoder = nn.Sequential(
            nn.Linear(encoder_dim, controller_dim),
            nn.GELU(),
        )

        self.g0_mu = nn.Linear(
            controller_dim,
            generator_dim,
        )

        self.g0_logvar = nn.Linear(
            controller_dim,
            generator_dim,
        )

        # Controller
        self.controller = nn.GRUCell(
            encoder_dim + generator_dim,
            controller_dim,
        )

        self.input_mu = nn.Linear(
            controller_dim,
            input_dim_latent,
        )

        self.input_logvar = nn.Linear(
            controller_dim,
            input_dim_latent,
        )

        # Autoregressive prior for inferred inputs
        self.input_prior = nn.Parameter(
            torch.tensor(0.8)
        )

        self.input_prior_logvar = nn.Parameter(
            torch.zeros(input_dim_latent)
        )

        # Generator
        self.generator = nn.GRUCell(
            input_dim_latent,
            generator_dim,
        )

        # Factors
        self.factor_readout = nn.Linear(
            generator_dim,
            factor_dim,
        )

        # Continuous observation reconstruction
        self.observation_readout = nn.Linear(
            factor_dim,
            input_dim,
        )

        self.observation_logvar = nn.Parameter(
            torch.zeros(input_dim)
        )

    def forward(self, x, mask):
        B, T, D = x.shape

        encoder_out, _ = self.encoder(x)

        pooled = (
            encoder_out * mask.unsqueeze(-1)
        ).sum(dim=1) / mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)

        initial = self.initial_encoder(pooled)

        g0_mu = self.g0_mu(initial)
        g0_logvar = self.g0_logvar(initial).clamp(-8, 5)

        g = sample_gaussian(
            g0_mu,
            g0_logvar,
        )

        controller_state = torch.zeros(
            B,
            self.controller.hidden_size,
            device=x.device,
        )

        previous_input = torch.zeros(
            B,
            self.input_dim_latent,
            device=x.device,
        )

        factors = []
        reconstructions = []
        input_mus = []
        input_logvars = []
        input_samples = []

        for t in range(T):
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    g,
                ],
                dim=-1,
            )

            controller_state = self.controller(
                controller_input,
                controller_state,
            )

            u_mu = self.input_mu(controller_state)

            u_logvar = self.input_logvar(
                controller_state
            ).clamp(-8, 5)

            u = sample_gaussian(
                u_mu,
                u_logvar,
            )

            g = self.generator(u, g)

            factor = self.factor_readout(g)

            reconstruction = self.observation_readout(
                factor
            )

            factors.append(factor)
            reconstructions.append(reconstruction)

            input_mus.append(u_mu)
            input_logvars.append(u_logvar)
            input_samples.append(u)

            previous_input = u

        factors = torch.stack(factors, dim=1)

        reconstruction = torch.stack(
            reconstructions,
            dim=1,
        )

        input_mus = torch.stack(
            input_mus,
            dim=1,
        )

        input_logvars = torch.stack(
            input_logvars,
            dim=1,
        )

        input_samples = torch.stack(
            input_samples,
            dim=1,
        )

        return {
            "factors": factors,
            "reconstruction": reconstruction,
            "g0_mu": g0_mu,
            "g0_logvar": g0_logvar,
            "input_mu": input_mus,
            "input_logvar": input_logvars,
            "input_samples": input_samples,
        }

    def loss(self, x, mask, output):
        recon = output["reconstruction"]

        obs_logvar = self.observation_logvar.clamp(
            -8, 8
        )

        recon_error = (
            (x - recon).pow(2)
            * torch.exp(-obs_logvar)
            + obs_logvar
        )

        recon_error = recon_error.sum(dim=-1)

        reconstruction_loss = (
            recon_error * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Initial condition KL
        g0_kl = gaussian_kl(
            output["g0_mu"],
            output["g0_logvar"],
            torch.zeros_like(output["g0_mu"]),
            torch.zeros_like(output["g0_logvar"]),
        )

        g0_kl = g0_kl.mean()

        # Autoregressive inferred-input prior KL
        u_mu = output["input_mu"]
        u_logvar = output["input_logvar"]
        u_samples = output["input_samples"]

        prior_mu = torch.zeros_like(u_mu)

        prior_mu[:, 1:, :] = (
            self.input_prior
            * u_samples[:, :-1, :]
        )

        prior_logvar = self.input_prior_logvar.clamp(
            -8, 8
        ).view(1, 1, -1).expand_as(u_logvar)

        u_kl = gaussian_kl(
            u_mu,
            u_logvar,
            prior_mu,
            prior_logvar,
        )

        input_kl = (
            u_kl * mask
        ).sum() / mask.sum().clamp_min(1.0)

        total = (
            reconstruction_loss
            + g0_kl
            + input_kl
        )

        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "g0_kl": g0_kl,
            "input_kl": input_kl,
        }

    @torch.no_grad()
    def encode(self, x):
        """
        Return posterior mean factors.

        x: [B, T, D]
        output: [B, T, factor_dim]
        """

        self.eval()

        B, T, D = x.shape

        encoder_out, _ = self.encoder(x)

        pooled = encoder_out.mean(dim=1)

        initial = self.initial_encoder(pooled)

        g = self.g0_mu(initial)

        controller_state = torch.zeros(
            B,
            self.controller.hidden_size,
            device=x.device,
        )

        previous_input = torch.zeros(
            B,
            self.input_dim_latent,
            device=x.device,
        )

        factors = []

        for t in range(T):
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    g,
                ],
                dim=-1,
            )

            controller_state = self.controller(
                controller_input,
                controller_state,
            )

            u = self.input_mu(controller_state)

            g = self.generator(u, g)

            factors.append(
                self.factor_readout(g)
            )

        return torch.stack(factors, dim=1)


# ============================================================
# 2. 非线性 Gaussian State Space Model
# ============================================================

class NonlinearGaussianSSM(nn.Module):
    """
    Nonlinear Gaussian State Space Model.

    State transition:
        z_t ~ N(f(z_{t-1}), Q)

    Observation:
        x_t ~ N(h(z_t), R)

    Variational posterior:
        q(z_1:T | x_1:T)
    """

    def __init__(
        self,
        input_dim=1024,
        state_dim=8,
        hidden_dim=256,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.state_dim = state_dim

        # Bidirectional inference network
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )

        self.q_mu = nn.Linear(
            hidden_dim,
            state_dim,
        )

        self.q_logvar = nn.Linear(
            hidden_dim,
            state_dim,
        )

        # Nonlinear transition function
        self.transition = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )

        # Nonlinear observation function
        self.emission = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

        self.initial_logvar = nn.Parameter(
            torch.zeros(state_dim)
        )

        self.process_logvar = nn.Parameter(
            torch.zeros(state_dim)
        )

        self.observation_logvar = nn.Parameter(
            torch.zeros(input_dim)
        )

    def infer(self, x):
        encoder_out, _ = self.encoder(x)

        features = self.posterior(encoder_out)

        mu = self.q_mu(features)

        logvar = self.q_logvar(
            features
        ).clamp(-8, 5)

        return mu, logvar

    def forward(self, x, mask):
        q_mu, q_logvar = self.infer(x)

        z = sample_gaussian(
            q_mu,
            q_logvar,
        )

        reconstruction = self.emission(z)

        return {
            "z": z,
            "q_mu": q_mu,
            "q_logvar": q_logvar,
            "reconstruction": reconstruction,
        }

    def loss(self, x, mask, output):
        q_mu = output["q_mu"]
        q_logvar = output["q_logvar"]
        z = output["z"]

        recon = output["reconstruction"]

        obs_logvar = self.observation_logvar.clamp(
            -8, 8
        )

        recon_error = (
            (x - recon).pow(2)
            * torch.exp(-obs_logvar)
            + obs_logvar
        )

        recon_error = recon_error.sum(dim=-1)

        reconstruction_loss = (
            recon_error * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Initial state prior
        initial_mu = torch.zeros_like(q_mu[:, 0, :])

        initial_logvar = self.initial_logvar.expand_as(
            initial_mu
        )

        initial_kl = gaussian_kl(
            q_mu[:, 0, :],
            q_logvar[:, 0, :],
            initial_mu,
            initial_logvar,
        ).mean()

        # Nonlinear transition prior
        previous_z = z[:, :-1, :]

        predicted_mu = self.transition(
            previous_z
        )

        process_logvar = self.process_logvar.clamp(
            -8, 8
        ).view(1, 1, -1).expand_as(
            predicted_mu
        )

        transition_kl = gaussian_kl(
            q_mu[:, 1:, :],
            q_logvar[:, 1:, :],
            predicted_mu,
            process_logvar,
        )

        transition_mask = mask[:, 1:]

        transition_loss = (
            transition_kl * transition_mask
        ).sum() / transition_mask.sum().clamp_min(1.0)

        total = (
            reconstruction_loss
            + initial_kl
            + transition_loss
        )

        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "initial_kl": initial_kl,
            "transition_kl": transition_loss,
        }

    @torch.no_grad()
    def encode(self, x):
        self.eval()

        mu, _ = self.infer(x)

        return mu


# ============================================================
# 3. 通用训练函数
# ============================================================

def train_sequence_model(
    model,
    sequences,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
    description="Training",
):
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    indices = np.arange(len(sequences))

    for epoch in range(epochs):
        np.random.shuffle(indices)

        model.train()

        epoch_loss = 0.0
        batches = 0

        for start in range(0, len(indices), batch_size):
            batch_ids = indices[
                start:start + batch_size
            ]

            batch_sequences = [
                sequences[int(i)]
                for i in batch_ids
            ]

            x, mask, lengths = prepare_batch(
                batch_sequences,
                device,
            )

            output = model(x, mask)

            losses = model.loss(
                x,
                mask,
                output,
            )

            loss = losses["total"]

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"[{description}] "
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss {epoch_loss / max(batches, 1):.6f}"
            )

    model.eval()

    return model


# ============================================================
# 4. 按 Layer 拟合 LFADS
# ============================================================

def fit_layerwise_lfads(
    layer_sequences,
    latent_dim=8,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
):
    models = []

    for layer in range(len(layer_sequences)):
        print(f"\nFitting LFADS Layer {layer}")

        sequences = layer_sequences[layer]

        model = LFADS(
            input_dim=1024,
            factor_dim=latent_dim,
        )

        model = train_sequence_model(
            model,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            description=f"LFADS Layer {layer}",
        )

        model = model.cpu()
        models.append(model)
        torch.cuda.empty_cache()

    return models


# ============================================================
# 5. 按 Layer 拟合非线性 Gaussian SSM
# ============================================================

def fit_layerwise_nlgssm(
    layer_sequences,
    latent_dim=8,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
):
    models = []

    for layer in range(len(layer_sequences)):
        print(f"\nFitting NLGSSM Layer {layer}")

        sequences = layer_sequences[layer]

        model = NonlinearGaussianSSM(
            input_dim=1024,
            state_dim=latent_dim,
        )

        model = train_sequence_model(
            model,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            description=f"NLGSSM Layer {layer}",
        )

        model = model.cpu()
        models.append(model)
        torch.cuda.empty_cache()

    return models


# ============================================================
# 6. 统一投影接口
# ============================================================

@torch.no_grad()
def transform_layerwise_sequences(
    hidden,
    models,
    method,
    device="cuda",
):
    """
    hidden:
        [29, T, 1024]

    output:
        [T, 29, latent_dim]
    """

    hidden = np.asarray(hidden)

    L, T, H = hidden.shape

    latent_dim = models[0].factor_dim if method == "lfads" else models[0].state_dim

    projected = np.empty(
        (T, L, latent_dim),
        dtype=np.float32,
    )

    for layer in range(L):
        model = models[layer].to(device)
        model.eval()

        x = torch.as_tensor(
            hidden[layer],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        if method == "lfads":
            z = model.encode(x)

        elif method == "nlgssm":
            z = model.encode(x)

        else:
            raise ValueError(
                f"Unknown method: {method}"
            )

        projected[:, layer, :] = (
            z.squeeze(0)
            .cpu()
            .numpy()
        )

        del x, z

        # 当前 Layer 转换完成，模型移回 CPU
        model.cpu()
        torch.cuda.empty_cache()

    return projected

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# 通用工具
# ============================================================

def prepare_batch(sequences, device):
    """
    sequences:
        list of [T, D]

    Returns:
        x:      [B, T, D]
        mask:   [B, T]
        lengths:[B]
    """

    lengths = torch.tensor(
        [len(x) for x in sequences],
        dtype=torch.long,
        device=device,
    )

    max_len = int(lengths.max())

    dim = sequences[0].shape[-1]

    x = torch.zeros(
        len(sequences),
        max_len,
        dim,
        dtype=torch.float32,
        device=device,
    )

    mask = torch.zeros(
        len(sequences),
        max_len,
        dtype=torch.float32,
        device=device,
    )

    for i, seq in enumerate(sequences):
        seq = torch.as_tensor(
            seq,
            dtype=torch.float32,
            device=device,
        )

        T = len(seq)

        x[i, :T] = seq
        mask[i, :T] = 1.0

    return x, mask, lengths


def gaussian_kl(
    q_mu,
    q_logvar,
    p_mu,
    p_logvar,
):
    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar)

    return 0.5 * (
        p_logvar
        - q_logvar
        + (q_var + (q_mu - p_mu).pow(2)) / p_var
        - 1.0
    ).sum(dim=-1)


def sample_gaussian(mu, logvar):
    return mu + torch.exp(
        0.5 * logvar
    ) * torch.randn_like(mu)


# ============================================================
# 1. LFADS
# ============================================================

class LFADS(nn.Module):
    """
    Continuous-observation LFADS.

    Components:
        Bidirectional encoder
        Initial-condition posterior
        Controller
        Inferred inputs
        Autoregressive input prior
        Recurrent generator
        Low-dimensional factors
        Gaussian observation model
    """

    def __init__(
        self,
        input_dim=1024,
        factor_dim=8,
        generator_dim=128,
        controller_dim=128,
        input_dim_latent=16,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.factor_dim = factor_dim
        self.generator_dim = generator_dim
        self.input_dim_latent = input_dim_latent

        # Bidirectional encoder
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=controller_dim,
            batch_first=True,
            bidirectional=True,
        )

        encoder_dim = controller_dim * 2

        # Initial generator state posterior
        self.initial_encoder = nn.Sequential(
            nn.Linear(encoder_dim, controller_dim),
            nn.GELU(),
        )

        self.g0_mu = nn.Linear(
            controller_dim,
            generator_dim,
        )

        self.g0_logvar = nn.Linear(
            controller_dim,
            generator_dim,
        )

        # Controller
        self.controller = nn.GRUCell(
            encoder_dim + generator_dim,
            controller_dim,
        )

        self.input_mu = nn.Linear(
            controller_dim,
            input_dim_latent,
        )

        self.input_logvar = nn.Linear(
            controller_dim,
            input_dim_latent,
        )

        # Autoregressive prior for inferred inputs
        self.input_prior = nn.Parameter(
            torch.tensor(0.8)
        )

        self.input_prior_logvar = nn.Parameter(
            torch.zeros(input_dim_latent)
        )

        # Generator
        self.generator = nn.GRUCell(
            input_dim_latent,
            generator_dim,
        )

        # Factors
        self.factor_readout = nn.Linear(
            generator_dim,
            factor_dim,
        )

        # Continuous observation reconstruction
        self.observation_readout = nn.Linear(
            factor_dim,
            input_dim,
        )

        self.observation_logvar = nn.Parameter(
            torch.zeros(input_dim)
        )

    def forward(self, x, mask):
        B, T, D = x.shape

        encoder_out, _ = self.encoder(x)

        pooled = (
            encoder_out * mask.unsqueeze(-1)
        ).sum(dim=1) / mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)

        initial = self.initial_encoder(pooled)

        g0_mu = self.g0_mu(initial)
        g0_logvar = self.g0_logvar(initial).clamp(-8, 5)

        g = sample_gaussian(
            g0_mu,
            g0_logvar,
        )

        controller_state = torch.zeros(
            B,
            self.controller.hidden_size,
            device=x.device,
        )

        previous_input = torch.zeros(
            B,
            self.input_dim_latent,
            device=x.device,
        )

        factors = []
        reconstructions = []
        input_mus = []
        input_logvars = []
        input_samples = []

        for t in range(T):
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    g,
                ],
                dim=-1,
            )

            controller_state = self.controller(
                controller_input,
                controller_state,
            )

            u_mu = self.input_mu(controller_state)

            u_logvar = self.input_logvar(
                controller_state
            ).clamp(-8, 5)

            u = sample_gaussian(
                u_mu,
                u_logvar,
            )

            g = self.generator(u, g)

            factor = self.factor_readout(g)

            reconstruction = self.observation_readout(
                factor
            )

            factors.append(factor)
            reconstructions.append(reconstruction)

            input_mus.append(u_mu)
            input_logvars.append(u_logvar)
            input_samples.append(u)

            previous_input = u

        factors = torch.stack(factors, dim=1)

        reconstruction = torch.stack(
            reconstructions,
            dim=1,
        )

        input_mus = torch.stack(
            input_mus,
            dim=1,
        )

        input_logvars = torch.stack(
            input_logvars,
            dim=1,
        )

        input_samples = torch.stack(
            input_samples,
            dim=1,
        )

        return {
            "factors": factors,
            "reconstruction": reconstruction,
            "g0_mu": g0_mu,
            "g0_logvar": g0_logvar,
            "input_mu": input_mus,
            "input_logvar": input_logvars,
            "input_samples": input_samples,
        }

    def loss(self, x, mask, output):
        recon = output["reconstruction"]

        obs_logvar = self.observation_logvar.clamp(
            -8, 8
        )

        recon_error = (
            (x - recon).pow(2)
            * torch.exp(-obs_logvar)
            + obs_logvar
        )

        recon_error = recon_error.sum(dim=-1)

        reconstruction_loss = (
            recon_error * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Initial condition KL
        g0_kl = gaussian_kl(
            output["g0_mu"],
            output["g0_logvar"],
            torch.zeros_like(output["g0_mu"]),
            torch.zeros_like(output["g0_logvar"]),
        )

        g0_kl = g0_kl.mean()

        # Autoregressive inferred-input prior KL
        u_mu = output["input_mu"]
        u_logvar = output["input_logvar"]
        u_samples = output["input_samples"]

        prior_mu = torch.zeros_like(u_mu)

        prior_mu[:, 1:, :] = (
            self.input_prior
            * u_samples[:, :-1, :]
        )

        prior_logvar = self.input_prior_logvar.clamp(
            -8, 8
        ).view(1, 1, -1).expand_as(u_logvar)

        u_kl = gaussian_kl(
            u_mu,
            u_logvar,
            prior_mu,
            prior_logvar,
        )

        input_kl = (
            u_kl * mask
        ).sum() / mask.sum().clamp_min(1.0)

        total = (
            reconstruction_loss
            + g0_kl
            + input_kl
        )

        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "g0_kl": g0_kl,
            "input_kl": input_kl,
        }

    @torch.no_grad()
    def encode(self, x):
        """
        Return posterior mean factors.

        x: [B, T, D]
        output: [B, T, factor_dim]
        """

        self.eval()

        B, T, D = x.shape

        encoder_out, _ = self.encoder(x)

        pooled = encoder_out.mean(dim=1)

        initial = self.initial_encoder(pooled)

        g = self.g0_mu(initial)

        controller_state = torch.zeros(
            B,
            self.controller.hidden_size,
            device=x.device,
        )

        previous_input = torch.zeros(
            B,
            self.input_dim_latent,
            device=x.device,
        )

        factors = []

        for t in range(T):
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    g,
                ],
                dim=-1,
            )

            controller_state = self.controller(
                controller_input,
                controller_state,
            )

            u = self.input_mu(controller_state)

            g = self.generator(u, g)

            factors.append(
                self.factor_readout(g)
            )

        return torch.stack(factors, dim=1)


# ============================================================
# 2. 非线性 Gaussian State Space Model
# ============================================================

class NonlinearGaussianSSM(nn.Module):
    """
    Nonlinear Gaussian State Space Model.

    State transition:
        z_t ~ N(f(z_{t-1}), Q)

    Observation:
        x_t ~ N(h(z_t), R)

    Variational posterior:
        q(z_1:T | x_1:T)
    """

    def __init__(
        self,
        input_dim=1024,
        state_dim=8,
        hidden_dim=256,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.state_dim = state_dim

        # Bidirectional inference network
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )

        self.q_mu = nn.Linear(
            hidden_dim,
            state_dim,
        )

        self.q_logvar = nn.Linear(
            hidden_dim,
            state_dim,
        )

        # Nonlinear transition function
        self.transition = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )

        # Nonlinear observation function
        self.emission = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

        self.initial_logvar = nn.Parameter(
            torch.zeros(state_dim)
        )

        self.process_logvar = nn.Parameter(
            torch.zeros(state_dim)
        )

        self.observation_logvar = nn.Parameter(
            torch.zeros(input_dim)
        )

    def infer(self, x):
        encoder_out, _ = self.encoder(x)

        features = self.posterior(encoder_out)

        mu = self.q_mu(features)

        logvar = self.q_logvar(
            features
        ).clamp(-8, 5)

        return mu, logvar

    def forward(self, x, mask):
        q_mu, q_logvar = self.infer(x)

        z = sample_gaussian(
            q_mu,
            q_logvar,
        )

        reconstruction = self.emission(z)

        return {
            "z": z,
            "q_mu": q_mu,
            "q_logvar": q_logvar,
            "reconstruction": reconstruction,
        }

    def loss(self, x, mask, output):
        q_mu = output["q_mu"]
        q_logvar = output["q_logvar"]
        z = output["z"]

        recon = output["reconstruction"]

        obs_logvar = self.observation_logvar.clamp(
            -8, 8
        )

        recon_error = (
            (x - recon).pow(2)
            * torch.exp(-obs_logvar)
            + obs_logvar
        )

        recon_error = recon_error.sum(dim=-1)

        reconstruction_loss = (
            recon_error * mask
        ).sum() / mask.sum().clamp_min(1.0)

        # Initial state prior
        initial_mu = torch.zeros_like(q_mu[:, 0, :])

        initial_logvar = self.initial_logvar.expand_as(
            initial_mu
        )

        initial_kl = gaussian_kl(
            q_mu[:, 0, :],
            q_logvar[:, 0, :],
            initial_mu,
            initial_logvar,
        ).mean()

        # Nonlinear transition prior
        previous_z = z[:, :-1, :]

        predicted_mu = self.transition(
            previous_z
        )

        process_logvar = self.process_logvar.clamp(
            -8, 8
        ).view(1, 1, -1).expand_as(
            predicted_mu
        )

        transition_kl = gaussian_kl(
            q_mu[:, 1:, :],
            q_logvar[:, 1:, :],
            predicted_mu,
            process_logvar,
        )

        transition_mask = mask[:, 1:]

        transition_loss = (
            transition_kl * transition_mask
        ).sum() / transition_mask.sum().clamp_min(1.0)

        total = (
            reconstruction_loss
            + initial_kl
            + transition_loss
        )

        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "initial_kl": initial_kl,
            "transition_kl": transition_loss,
        }

    @torch.no_grad()
    def encode(self, x):
        self.eval()

        mu, _ = self.infer(x)

        return mu


# ============================================================
# 3. 通用训练函数
# ============================================================

def train_sequence_model(
    model,
    sequences,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
    description="Training",
):
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    indices = np.arange(len(sequences))

    for epoch in range(epochs):
        np.random.shuffle(indices)

        model.train()

        epoch_loss = 0.0
        batches = 0

        for start in range(0, len(indices), batch_size):
            batch_ids = indices[
                start:start + batch_size
            ]

            batch_sequences = [
                sequences[int(i)]
                for i in batch_ids
            ]

            x, mask, lengths = prepare_batch(
                batch_sequences,
                device,
            )

            output = model(x, mask)

            losses = model.loss(
                x,
                mask,
                output,
            )

            loss = losses["total"]

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"[{description}] "
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss {epoch_loss / max(batches, 1):.6f}"
            )

    model.eval()

    return model


# ============================================================
# 4. 按 Layer 拟合 LFADS
# ============================================================

def fit_layerwise_lfads(
    layer_sequences,
    latent_dim=8,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
):
    models = []

    for layer in range(len(layer_sequences)):
        print(f"\nFitting LFADS Layer {layer}")

        sequences = layer_sequences[layer]

        model = LFADS(
            input_dim=1024,
            factor_dim=latent_dim,
        )

        model = train_sequence_model(
            model,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            description=f"LFADS Layer {layer}",
        )

        model = model.cpu()
        models.append(model)
        torch.cuda.empty_cache()

    return models


# ============================================================
# 5. 按 Layer 拟合非线性 Gaussian SSM
# ============================================================

def fit_layerwise_nlgssm(
    layer_sequences,
    latent_dim=8,
    epochs=100,
    batch_size=4,
    learning_rate=1e-3,
    device="cuda",
):
    models = []

    for layer in range(len(layer_sequences)):
        print(f"\nFitting NLGSSM Layer {layer}")

        sequences = layer_sequences[layer]

        model = NonlinearGaussianSSM(
            input_dim=1024,
            state_dim=latent_dim,
        )

        model = train_sequence_model(
            model,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            description=f"NLGSSM Layer {layer}",
        )

        model = model.cpu()
        models.append(model)
        torch.cuda.empty_cache()

    return models


# ============================================================
# 6. 统一投影接口
# ============================================================

@torch.no_grad()
def transform_layerwise_sequences(
    hidden,
    models,
    method,
    device="cuda",
):
    """
    hidden:
        [29, T, 1024]

    output:
        [T, 29, latent_dim]
    """

    hidden = np.asarray(hidden)

    L, T, H = hidden.shape

    latent_dim = models[0].factor_dim if method == "lfads" else models[0].state_dim

    projected = np.empty(
        (T, L, latent_dim),
        dtype=np.float32,
    )

    for layer in range(L):
        model = models[layer].to(device)
        model.eval()

        x = torch.as_tensor(
            hidden[layer],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        if method == "lfads":
            z = model.encode(x)

        elif method == "nlgssm":
            z = model.encode(x)

        else:
            raise ValueError(
                f"Unknown method: {method}"
            )

        projected[:, layer, :] = (
            z.squeeze(0)
            .cpu()
            .numpy()
        )

        del x, z

        # 当前 Layer 转换完成，模型移回 CPU
        model.cpu()
        torch.cuda.empty_cache()

    return projected
