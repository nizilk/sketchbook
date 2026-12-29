
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from tqdm import tqdm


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
    LFADS architecture for continuous-valued observations.

    Standard LFADS components:
    - Bidirectional generator encoder
    - Bidirectional controller encoder
    - Initial-condition posterior q(g0 | x)
    - Controller RNN
    - Inferred-input posterior q(u_t | x, g)
    - Autoregressive prior p(u_t | u_{t-1})
    - Recurrent generator
    - Low-dimensional factors
    - Gaussian observation model for continuous Hidden States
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
        self.controller_dim = controller_dim
        self.input_dim_latent = input_dim_latent

        # Normalize each hidden-state feature.
        self.register_buffer(
            "input_mean",
            torch.zeros(input_dim),
        )
        self.register_buffer(
            "input_std",
            torch.ones(input_dim),
        )

        # Separate bidirectional encoder for initial condition.
        self.initial_encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=controller_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.g0_mu = nn.Linear(
            controller_dim * 2,
            generator_dim,
        )
        self.g0_logvar = nn.Linear(
            controller_dim * 2,
            generator_dim,
        )

        # Separate bidirectional encoder for controller inputs.
        self.controller_encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=controller_dim,
            batch_first=True,
            bidirectional=True,
        )

        # Controller receives encoder output and previous factors.
        self.controller = nn.GRUCell(
            controller_dim * 2 + factor_dim,
            controller_dim,
        )

        self.controller_initial = nn.Parameter(
            torch.zeros(controller_dim)
        )

        self.input_mu = nn.Linear(
            controller_dim,
            input_dim_latent,
        )
        self.input_logvar = nn.Linear(
            controller_dim,
            input_dim_latent,
        )

        # Autoregressive prior for inferred inputs.
        # Diagonal AR coefficients are constrained to (-1, 1).
        prior_ar_tau = 10.0
        prior_stationary_var = 0.1

        alpha_init = math.exp(-1.0 / prior_ar_tau)
        alpha_raw_init = math.log(
            alpha_init / (1.0 - alpha_init)
        )

        self.input_ar_raw = nn.Parameter(
            torch.full(
                (input_dim_latent,),
                alpha_raw_init,
            )
        )

        self.input_prior_logvar = nn.Parameter(
            torch.full(
                (input_dim_latent,),
                math.log(prior_stationary_var),
            )
        )

        # Recurrent generator.
        self.generator = nn.GRUCell(
            input_dim_latent,
            generator_dim,
        )

        # Low-dimensional temporal factors.
        self.factor_readout = nn.Linear(
            generator_dim,
            factor_dim,
        )

        # Continuous observation model.
        self.observation_readout = nn.Linear(
            factor_dim,
            input_dim,
        )
        self.observation_logvar = nn.Parameter(
            torch.zeros(input_dim)
        )

    def set_normalizer(self, mean, std):
        self.input_mean.copy_(
            torch.as_tensor(
                mean,
                dtype=self.input_mean.dtype,
                device=self.input_mean.device,
            )
        )
        self.input_std.copy_(
            torch.as_tensor(
                std,
                dtype=self.input_std.dtype,
                device=self.input_std.device,
            ).clamp_min(torch.finfo(self.input_std.dtype).eps)
        )

    def normalize(self, x):
        return (x - self.input_mean) / self.input_std

    @staticmethod
    def sample_gaussian(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    @staticmethod
    def gaussian_kl(q_mu, q_logvar, p_mu, p_logvar):
        q_var = torch.exp(q_logvar)
        p_var = torch.exp(p_logvar)

        return 0.5 * (
            p_logvar
            - q_logvar
            + (q_var + (q_mu - p_mu).pow(2)) / p_var
            - 1.0
        ).sum(dim=-1)

    def _encode(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        # Initial-condition encoder.
        _, initial_hidden = self.initial_encoder(packed)

        initial_features = torch.cat(
            [
                initial_hidden[-2],
                initial_hidden[-1],
            ],
            dim=-1,
        )

        g0_mu = self.g0_mu(initial_features)
        g0_logvar = self.g0_logvar(
            initial_features
        ).clamp(-8, 5)

        # Controller encoder.
        packed_controller, _ = self.controller_encoder(packed)

        controller_features, _ = (
            nn.utils.rnn.pad_packed_sequence(
                packed_controller,
                batch_first=True,
                total_length=x.shape[1],
            )
        )

        return controller_features, g0_mu, g0_logvar

    def forward(self, x, mask):
        x = self.normalize(x)

        batch_size, time_steps, _ = x.shape
        lengths = mask.sum(dim=1).long()

        encoder_out, g0_mu, g0_logvar = self._encode(
            x,
            lengths,
        )

        # Sample initial generator state.
        g = self.sample_gaussian(
            g0_mu,
            g0_logvar,
        )

        controller_state = (
            self.controller_initial
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        previous_factor = self.factor_readout(g)

        previous_input = x.new_zeros(
            batch_size,
            self.input_dim_latent,
        )

        factors = []
        reconstructions = []
        input_mus = []
        input_logvars = []
        input_samples = []

        for t in range(time_steps):
            active = mask[:, t].unsqueeze(-1).bool()

            # Controller uses the previous factor.
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    previous_factor,
                ],
                dim=-1,
            )

            new_controller_state = self.controller(
                controller_input,
                controller_state,
            )

            controller_state = torch.where(
                active,
                new_controller_state,
                controller_state,
            )

            # Approximate posterior of inferred input.
            u_mu = self.input_mu(controller_state)
            u_logvar = self.input_logvar(
                controller_state
            ).clamp(-8, 5)

            u = self.sample_gaussian(
                u_mu,
                u_logvar,
            )

            # Do not update padded sequences.
            u = torch.where(
                active,
                u,
                previous_input,
            )

            # Generator update.
            new_g = self.generator(u, g)
            g = torch.where(active, new_g, g)

            factor = self.factor_readout(g)
            reconstruction = self.observation_readout(factor)

            previous_factor = torch.where(
                active,
                factor,
                previous_factor,
            )
            previous_input = u

            factors.append(factor)
            reconstructions.append(reconstruction)
            input_mus.append(u_mu)
            input_logvars.append(u_logvar)
            input_samples.append(u)

        return {
            "factors": torch.stack(factors, dim=1),
            "reconstruction": torch.stack(
                reconstructions,
                dim=1,
            ),
            "g0_mu": g0_mu,
            "g0_logvar": g0_logvar,
            "input_mu": torch.stack(input_mus, dim=1),
            "input_logvar": torch.stack(input_logvars, dim=1),
            "input_samples": torch.stack(input_samples, dim=1),
        }


    def loss(self, x, mask, output, kl_weight=1.0,):

        x = self.normalize(x)
        recon = output["reconstruction"]

        # Gaussian negative log likelihood.
        obs_logvar = self.observation_logvar.clamp(-8, 8)

        recon_error = 0.5 * (
            (x - recon).pow(2) * torch.exp(-obs_logvar)
            + obs_logvar
            + torch.log(x.new_tensor(2.0 * torch.pi))
        )

        recon_error = recon_error.sum(dim=-1)

        # Reconstruction cost for each sequence.
        reconstruction_per_sequence = (
            recon_error * mask
        ).sum(dim=1)

        # Initial-state KL for each sequence.
        g0_kl_per_sequence = self.gaussian_kl(
            output["g0_mu"],
            output["g0_logvar"],
            torch.zeros_like(output["g0_mu"]),
            torch.zeros_like(output["g0_logvar"]),
        )

        # Inferred-input KL.
        u_mu = output["input_mu"]
        u_logvar = output["input_logvar"]
        u_samples = output["input_samples"]

        prior_mu = torch.zeros_like(u_mu)

        rho = torch.sigmoid(
            self.input_ar_raw
        ).clamp(max=1.0 - 1e-5)

        if u_mu.shape[1] > 1:
            prior_mu[:, 1:, :] = (
                rho * u_samples[:, :-1, :]
            )

        stationary_logvar = self.input_prior_logvar.clamp(
            -8, 8
        )

        process_logvar = (
            stationary_logvar
            + torch.log1p(-rho.square())
        )

        prior_logvar = (
            stationary_logvar
            .view(1, 1, -1)
            .expand_as(u_logvar)
            .clone()
        )

        if u_mu.shape[1] > 1:
            prior_logvar[:, 1:, :] = (
                process_logvar.view(1, 1, -1)
            )

        input_kl_per_step = self.gaussian_kl(
            u_mu,
            u_logvar,
            prior_mu,
            prior_logvar,
        )

        input_kl_per_sequence = (
            input_kl_per_step * mask
        ).sum(dim=1)

        # ELBO cost: sum over time, then average over sequences.
        reconstruction_loss = reconstruction_per_sequence.mean()
        g0_kl = g0_kl_per_sequence.mean()
        input_kl = input_kl_per_sequence.mean()

        total = reconstruction_loss + kl_weight * ( g0_kl + input_kl )

        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "g0_kl": g0_kl,
            "input_kl": input_kl,
        }


    @torch.no_grad()
    def encode(self, x):
        self.eval()
        x = self.normalize(x)

        batch_size, time_steps, _ = x.shape
        lengths = torch.full(
            (batch_size,),
            time_steps,
            dtype=torch.long,
            device=x.device,
        )

        encoder_out, g0_mu, _ = self._encode(
            x,
            lengths,
        )

        # Use posterior means for deterministic projection.
        g = g0_mu

        controller_state = (
            self.controller_initial
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        previous_factor = self.factor_readout(g)

        factors = []

        for t in range(time_steps):
            controller_input = torch.cat(
                [
                    encoder_out[:, t, :],
                    previous_factor,
                ],
                dim=-1,
            )

            controller_state = self.controller(
                controller_input,
                controller_state,
            )

            # Use posterior mean, not a random sample.
            u = self.input_mu(controller_state)

            g = self.generator(u, g)
            factor = self.factor_readout(g)

            factors.append(factor)
            previous_factor = factor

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
    batch_size=1,
    learning_rate=1e-3,
    device="cuda",
    description="Training",
    kl_warmup_epochs=10,
):
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    indices = np.arange(len(sequences))

    for epoch in tqdm(range(epochs), desc=f"[{description}]"):
        np.random.shuffle(indices)

        model.train()

        # KL weight increases linearly from 0 to 1.
        if isinstance(model, LFADS):
            kl_weight = min(
                1.0,
                (epoch + 1) / max(kl_warmup_epochs, 1),
            )
        else:
            kl_weight = 1.0

        epoch_metrics = {}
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

            if isinstance(model, LFADS):
                losses = model.loss(
                    x,
                    mask,
                    output,
                    kl_weight=kl_weight,
                )
            else:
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

            # Record every loss component.
            for key, value in losses.items():
                epoch_metrics[key] = (
                    epoch_metrics.get(key, 0.0)
                    + value.detach().item()
                )

            batches += 1

            del x, mask, lengths, output, losses

        averages = {
            key: value / max(batches, 1)
            for key, value in epoch_metrics.items()
        }

        if isinstance(model, LFADS):
            tqdm.write(
                f"[{description}] "
                f"Epoch {epoch + 1}/{epochs} | "
                f"Total: {averages['total']:.4f} | "
                f"Recon: {averages['reconstruction']:.4f} | "
                f"G0 KL: {averages['g0_kl']:.4f} | "
                f"Input KL: {averages['input_kl']:.4f} | "
                f"KL Weight: {kl_weight:.3f}"
            )
        else:
            tqdm.write(
                f"[{description}] "
                f"Epoch {epoch + 1}/{epochs} | "
                + " | ".join(
                    f"{key}: {value:.4f}"
                    for key, value in averages.items()
                )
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
    batch_size=1,
    learning_rate=1e-3,
    device="cuda",
    kl_warmup_epochs=10,
):
    models = []

    for layer in range(len(layer_sequences)):
        print(f"\nFitting LFADS Layer {layer}")

        sequences = layer_sequences[layer]

        model = LFADS(
            input_dim=sequences[0].shape[-1],
            factor_dim=latent_dim,
        )

        # Calculate feature-wise statistics for this layer.
        total_sum = np.zeros(
            model.input_dim,
            dtype=np.float64,
        )
        total_sq_sum = np.zeros(
            model.input_dim,
            dtype=np.float64,
        )
        total_count = 0

        for sequence in sequences:
            sequence = np.asarray(
                sequence,
                dtype=np.float64,
            )
            total_sum += sequence.sum(axis=0)
            total_sq_sum += (sequence ** 2).sum(axis=0)
            total_count += len(sequence)

        mean = total_sum / total_count
        variance = (
            total_sq_sum / total_count
            - mean ** 2
        )
        std = np.sqrt(np.maximum(variance, 0.0))

        model.set_normalizer(mean, std)

        model = train_sequence_model(
            model,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            description=f"LFADS Layer {layer}",
            kl_warmup_epochs=kl_warmup_epochs,
        )

        model = model.cpu()
        models.append(model)

        if torch.cuda.is_available():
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



# ============================================================
# 7. 保存和加载lfads
# ============================================================
def save_layerwise_lfads(
    models,
    save_path,
    metadata=None,
):
    """
    Save all layer-wise LFADS models.
    """

    if not models:
        raise ValueError("No LFADS models to save.")

    first = models[0]

    model_config = {
        "input_dim": first.input_dim,
        "factor_dim": first.factor_dim,
        "generator_dim": first.generator_dim,
        "controller_dim": first.controller_dim,
        "input_dim_latent": first.input_dim_latent,
    }

    checkpoint = {
        "format_version": 1,
        "model_config": model_config,
        "num_layers": len(models),
        "models": [
            {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }
            for model in models
        ],
        "metadata": metadata or {},
    }

    torch.save(checkpoint, save_path)

    print(f"LFADS models saved to: {save_path}")


def load_layerwise_lfads(
    checkpoint_path,
    device="cpu",
):
    """
    Load all layer-wise LFADS models.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint version.")

    model_config = checkpoint["model_config"]

    models = []

    for state_dict in checkpoint["models"]:
        model = LFADS(**model_config)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        models.append(model)

    if len(models) != checkpoint["num_layers"]:
        raise RuntimeError("Loaded model count is incorrect.")

    metadata = checkpoint["metadata"]

    print(f"Loaded {len(models)} LFADS models.")

    return models, metadata


