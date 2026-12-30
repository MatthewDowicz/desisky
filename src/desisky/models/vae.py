"""
Variational Autoencoder (VAE) for DESI sky spectra.

This module provides a VAE architecture for encoding sky spectra into a low-dimensional
latent space and reconstructing them. The VAE can be used for:
- Dimensionality reduction and compression of sky spectra
- Anomaly detection via reconstruction error
- Interpolation in latent space between different sky conditions
- Analysis of latent-space structure vs. physical parameters

The VAE is typically used as part of the Latent Diffusion Model (LDM) pipeline,
but can also be used standalone for the above tasks.
"""

from typing import Any, Optional, Dict, Sequence
import jax
import jax.numpy as jnp
import equinox as eqx

from desisky.io.model_io import register_model, ModelSpec

DEFAULT_HIDDEN_DIMS = (1000, 800, 600, 500, 300)
DEFAULT_MEAN_HEAD_ACTIVATION = "relu"
MEAN_HEAD_ACTIVATIONS = {"relu": jax.nn.relu, "leaky_relu": jax.nn.leaky_relu}


def _forward_sequential(seq: eqx.nn.Sequential, x: jnp.ndarray) -> jnp.ndarray:
    """Apply a Sequential of Linear+activation layers to single or batched input.

    Uses ``x @ weight.T`` instead of ``weight @ x`` for Linear layers, so it
    handles both ``(features,)`` and ``(batch, features)`` inputs without
    ``vmap``.  This avoids a JAX XLA compilation issue where ``vmap`` inside
    ``filter_jit`` fails on certain GPU architectures (e.g. A100s with
    JAX >= 0.9.1).
    """
    for layer in seq.layers:
        if isinstance(layer, eqx.nn.Linear):
            x = x @ layer.weight.T
            if layer.bias is not None:
                x = x + layer.bias
        else:
            x = layer(x)
    return x


class SkyVAE(eqx.Module):
    """
    Variational Autoencoder for DESI sky spectra.

    This VAE compresses sky spectra into a low-dimensional latent representation
    and can reconstruct them. The architecture consists of:
    - Encoder: Maps input spectrum → latent distribution (mean, log_var)
    - Decoder: Maps latent vector → reconstructed spectrum

    Attributes
    ----------
    in_channels : int
        Number of wavelength bins in input spectrum
    latent_dim : int
        Dimensionality of the latent space
    hidden_dims : tuple of int
        Encoder widths, mirrored in the decoder
    mean_head_activation : str
        Activation between the two posterior-mean projections
    common_fc : eqx.nn.Sequential
        Shared encoder layers before mean/logvar split
    mean_fc : eqx.nn.Sequential
        Layers that produce latent mean
    log_var_fc : eqx.nn.Sequential
        Layers that produce latent log-variance
    decoder_fcs : eqx.nn.Sequential
        Decoder layers that reconstruct spectrum from latent

    Examples
    --------
    Basic usage with pretrained weights:

    >>> from desisky.io import load_builtin
    >>> vae, meta = load_builtin("vae")
    >>>
    >>> # Encode a sky spectrum
    >>> mean, logvar = vae.encode(sky_spectrum)
    >>>
    >>> # Sample from latent space and decode
    >>> import jax.random as jr
    >>> latent = vae.sample(mean, logvar, jr.PRNGKey(0))
    >>> reconstructed = vae.decode(latent)
    >>>
    >>> # Or do everything at once
    >>> result = vae(sky_spectrum, jr.PRNGKey(0))
    >>> # result contains: 'mean', 'logvar', 'output', 'latent'

    For batch processing (no vmap needed):

    >>> # Encode batch of spectra
    >>> means, logvars = vae.encode(batch_of_spectra)
    >>>
    >>> # Decode batch of latents
    >>> reconstructed_batch = vae.decode(batch_of_latents)
    >>>
    >>> # jax.vmap also still works:
    >>> means, logvars = jax.vmap(vae.encode)(batch_of_spectra)
    """

    in_channels: int
    latent_dim: int
    hidden_dims: tuple[int, ...] = eqx.field(static=True)
    mean_head_activation: str = eqx.field(static=True)
    common_fc: eqx.nn.Sequential
    mean_fc: eqx.nn.Sequential
    log_var_fc: eqx.nn.Sequential
    decoder_fcs: eqx.nn.Sequential

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        key: Optional[Any] = None,
        *,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        mean_head_activation: str = DEFAULT_MEAN_HEAD_ACTIVATION,
    ):
        """
        Initialize the VAE.

        Parameters
        ----------
        in_channels : int
            Number of wavelength bins in input spectrum (typically 7781 for DESI)
        latent_dim : int
            Dimensionality of latent space (e.g., 8)
        key : jax.random.PRNGKey, optional
            Random key for initialization. If None, uses PRNGKey(0)
        hidden_dims : sequence of int, optional
            Widths of the five encoder layers before the latent projection
        mean_head_activation : {"relu", "leaky_relu"}, optional
            Activation between the two posterior-mean projections
        """
        self.hidden_dims = tuple(hidden_dims)
        if len(self.hidden_dims) != 5 or any(
            not isinstance(width, int) or width <= 0 for width in self.hidden_dims
        ):
            raise ValueError("hidden_dims must contain five positive integers")
        if mean_head_activation not in MEAN_HEAD_ACTIVATIONS:
            raise ValueError(f"Unknown mean-head activation: {mean_head_activation!r}")
        self.mean_head_activation = mean_head_activation
        h1, h2, h3, h4, h5 = self.hidden_dims

        if key is None:
            key = jax.random.PRNGKey(0)

        keys = jax.random.split(key, 16)

        self.in_channels = in_channels
        self.latent_dim = latent_dim

        # Encoder: spectrum → latent representation
        self.common_fc = eqx.nn.Sequential([
            eqx.nn.Linear(in_channels, h1, key=keys[0]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h1, h2, key=keys[1]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h2, h3, key=keys[2]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h3, h4, key=keys[3]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h4, h5, key=keys[4]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h5, self.latent_dim, key=keys[5])
        ])

        # Mean and log-variance heads
        self.mean_fc = eqx.nn.Sequential([
            eqx.nn.Linear(self.latent_dim, self.latent_dim, key=keys[6]),
            eqx.nn.Lambda(MEAN_HEAD_ACTIVATIONS[mean_head_activation]),
            eqx.nn.Linear(self.latent_dim, self.latent_dim, key=keys[7])
        ])

        self.log_var_fc = eqx.nn.Sequential([
            eqx.nn.Linear(self.latent_dim, self.latent_dim, key=keys[8]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(self.latent_dim, self.latent_dim, key=keys[9])
        ])

        # Decoder: latent → reconstructed spectrum
        self.decoder_fcs = eqx.nn.Sequential([
            eqx.nn.Linear(self.latent_dim, h5, key=keys[10]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h5, h4, key=keys[11]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h4, h3, key=keys[12]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h3, h2, key=keys[13]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h2, h1, key=keys[14]),
            eqx.nn.Lambda(jax.nn.relu),
            eqx.nn.Linear(h1, in_channels, key=keys[15])
        ])

    def __call__(self, x: jnp.ndarray, key: jax.random.PRNGKey) -> Dict[str, jnp.ndarray]:
        """
        Full forward pass: encode, sample, decode.

        Handles both single samples and batches natively (no vmap).

        Parameters
        ----------
        x : jnp.ndarray
            Input spectrum. Shape ``(in_channels,)`` for single sample
            or ``(batch_size, in_channels)`` for batch.
        key : jax.random.PRNGKey
            Random key for sampling latent space.

        Returns
        -------
        dict
            Dictionary containing:
            - 'mean': Latent mean(s)
            - 'logvar': Latent log-variance(s)
            - 'latent': Sampled latent vector(s)
            - 'output': Reconstructed spectrum/spectra

        Examples
        --------
        Single sample:
        >>> result = vae(single_spectrum, key)
        >>> result['mean'].shape  # (latent_dim,)

        Batch processing:
        >>> result = vae(batch_of_spectra, key)
        >>> result['mean'].shape  # (batch_size, latent_dim)
        """
        mean, logvar = self.encode(x)
        z = self.sample(mean, logvar, key)
        out = self.decode(z)
        return {'mean': mean, 'logvar': logvar, 'latent': z, 'output': out}

    def encode(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Encode input spectrum to latent distribution parameters.

        Handles both single inputs ``(in_channels,)`` and batches
        ``(batch_size, in_channels)``.

        Parameters
        ----------
        x : jnp.ndarray
            Input spectrum of shape ``(in_channels,)`` or
            ``(batch_size, in_channels)``.

        Returns
        -------
        mean : jnp.ndarray
            Latent mean, shape ``(latent_dim,)`` or ``(batch_size, latent_dim)``.
        logvar : jnp.ndarray
            Latent log-variance, same shape as mean.
        """
        out = _forward_sequential(self.common_fc, x)
        mean = _forward_sequential(self.mean_fc, out)
        log_var = _forward_sequential(self.log_var_fc, out)
        return mean, log_var

    def sample(
        self,
        mean: jnp.ndarray,
        log_var: jnp.ndarray,
        key: jax.random.PRNGKey
    ) -> jnp.ndarray:
        """
        Sample from latent distribution using reparameterization trick.

        This method handles both single samples and batches through JAX broadcasting.
        When called with batched inputs, all samples use the same random key.

        Parameters
        ----------
        mean : jnp.ndarray
            Latent mean. Shape (latent_dim,) for single sample
            or (batch_size, latent_dim) for batch.
        log_var : jnp.ndarray
            Latent log-variance. Shape (latent_dim,) for single sample
            or (batch_size, latent_dim) for batch.
        key : jax.random.PRNGKey
            Random key for sampling (shared across batch if batched)

        Returns
        -------
        z : jnp.ndarray
            Sampled latent vector(s). Shape matches input mean/log_var.
        """
        std = jnp.exp(0.5 * log_var)
        epsilon = jax.random.normal(key, std.shape)
        z = epsilon * std + mean
        return z

    def decode(self, z: jnp.ndarray) -> jnp.ndarray:
        """
        Decode latent vector to reconstructed spectrum.

        Handles both single latents ``(latent_dim,)`` and batches
        ``(batch_size, latent_dim)``.

        Parameters
        ----------
        z : jnp.ndarray
            Latent vector, shape ``(latent_dim,)`` or
            ``(batch_size, latent_dim)``.

        Returns
        -------
        spectrum : jnp.ndarray
            Reconstructed spectrum, shape ``(in_channels,)`` or
            ``(batch_size, in_channels)``.
        """
        return _forward_sequential(self.decoder_fcs, z)


def make_SkyVAE(
    *,
    in_channels: int,
    latent_dim: int,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    mean_head_activation: str = DEFAULT_MEAN_HEAD_ACTIVATION,
    key: Optional[Any] = None
) -> SkyVAE:
    """
    Constructor for the SkyVAE architecture.

    Accepts exactly the kwargs stored under 'meta["arch"]' in the checkpoint header.

    Parameters
    ----------
    in_channels : int
        Number of wavelength bins in input spectrum
    latent_dim : int
        Dimensionality of latent space
    hidden_dims : sequence of int, optional
        Widths of the five encoder layers before the latent projection
    mean_head_activation : {"relu", "leaky_relu"}, optional
        Activation between the two posterior-mean projections
    key : jax.random.PRNGKey, optional
        Random key for initialization. If None, uses PRNGKey(0)

    Returns
    -------
    SkyVAE
        Initialized VAE model
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    return SkyVAE(
        in_channels=in_channels,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        mean_head_activation=mean_head_activation,
        key=key
    )


# Register this model kind with the IO registry
register_model(
    "vae",
    ModelSpec(constructor=make_SkyVAE, resource="vae_weights.eqx"),
)
