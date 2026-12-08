import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import ArrayLike
from scipy.linalg import eig


def safe_log(x: ArrayLike) -> ArrayLike:
    """Backpropagation-safe log function. See:
    https://docs.kidger.site/equinox/api/debug/

    Args:
        x (ArrayLike): Input value.

    Returns:
        ArrayLike: Log of the input value.
    """
    safe_x = jnp.where(x > 0.0, x, 1.0)
    y = jnp.where(x > 0.0, jnp.log(safe_x), 0.0)
    return y


def signed_log(x: ArrayLike) -> ArrayLike:
    """Signed log that can take in positive and negative values.
    Note that the log is shifted by 1 to avoid a singularity at 0.

    Args:
        x (ArrayLike): Input value.

    Returns:
        ArrayLike: Signed log of the input value.
    """
    return jnp.sign(x) * safe_log(jnp.abs(x) + 1.0)


def inverse_signed_log(y: ArrayLike) -> ArrayLike:
    """Inverse of the signed log function.

    Args:
        y (ArrayLike): Input value.

    Returns:
        ArrayLike: Inverse of the signed log function.
    """
    return jnp.sign(y) * (jnp.exp(jnp.abs(y)) - 1)


def soft_clip(x: ArrayLike, min_value: ArrayLike, max_value: ArrayLike, sharpness: float = 2.0, eps: float = 1e-6) -> ArrayLike:
    """A smooth alternative to clipping that uses a tanh function.

    Args:
        x (ArrayLike): the value(s) to be clipped.
        min_value (ArrayLike): the minimum value(s) to clip to.
        max_value (ArrayLike): the maximum value(s) to clip to.
        sharpness (float, optional): controls how hard the transition is. Infinite sharpness should correspond to hard clipping. Defaults to 1.0.

    Returns:
        ArrayLike: the clipped value(s).
    """
    # Compute the center and half the range.
    center = (min_value + max_value) / 2.0
    half_range = (max_value - min_value) / 2.0

    # Avoid division by a tiny half_range by replacing values smaller than eps with eps.
    effective_half_range = jnp.where(jnp.abs(half_range) < eps, eps, half_range)

    # Apply the soft clipping using a scaled hyperbolic tangent.
    return center + half_range * jnp.tanh(sharpness * (x - center) / effective_half_range)


def smooth_clamp(x: ArrayLike, min_value: ArrayLike, max_value: ArrayLike, min_width: float, max_width: float) -> ArrayLike:
    """A smooth alternative to clipping built from two softplus ramps, bounded to [min_value, max_value].

    Away from the bounds the output follows x (closely but not exactly),
    deviating by roughly width * exp(-distance / width) near each bound.
    A larger width smooths more gradually but bends more of the range of x.
    Requires max_value > min_value.

    Args:
        x (ArrayLike): the value(s) to be clamped.
        min_value (ArrayLike): the minimum value(s) to clamp to.
        max_value (ArrayLike): the maximum value(s) to clamp to.
        min_width (float): the width of the smoothing region near min_value.
        max_width (float): the width of the smoothing region near max_value.

    Returns:
        ArrayLike: the clamped value(s).
    """
    # The lower ramp always lifts its input, so the upper ramp hinges just below max_value,
    # at the inverse softplus point that the lower ramp maps exactly onto max_value.
    scaled_range = (max_value - min_value) / min_width
    hinge_fraction = -jnp.expm1(-scaled_range)
    log_hinge_fraction = jnp.log(hinge_fraction)
    upper_hinge = max_value + min_width * log_hinge_fraction
    scaled_distance_below_hinge = (upper_hinge - x) / max_width
    ramp_below_hinge = jax.nn.softplus(scaled_distance_below_hinge)
    x_upper_clamped = upper_hinge - max_width * ramp_below_hinge
    scaled_distance_above_min = (x_upper_clamped - min_value) / min_width
    ramp_above_min = jax.nn.softplus(scaled_distance_above_min)
    x_clamped = min_value + min_width * ramp_above_min
    return x_clamped


def identity_clamp(x: ArrayLike, min_value: ArrayLike, max_value: ArrayLike, min_width: float, max_width: float) -> ArrayLike:
    """A smooth alternative to clipping that returns x unchanged in its interior, bounded to [min_value, max_value].

    Between the knees min_value + min_width and max_value - max_width the output is exactly x.
    Past the upper knee it approaches max_value as max_value - max_width * exp(-overshoot / max_width),
    with overshoot the distance of x past the knee, and the lower knee mirrors it.
    The gradient is 1 at each knee and exp(-overshoot / width) past it, so it is continuous,
    and positive until it underflows far past a bound.
    smooth_clamp bends the whole range slightly, this bends only the outer width at each bound.
    Requires min_width > 0 and max_width > 0, a zero width gives a NaN gradient everywhere,
    and max_value - min_value >= min_width + max_width, so that the knees do not cross.

    Args:
        x (ArrayLike): the value(s) to be clamped.
        min_value (ArrayLike): the minimum value(s) to clamp to.
        max_value (ArrayLike): the maximum value(s) to clamp to.
        min_width (float): the distance from min_value to the lower knee.
        max_width (float): the distance from the upper knee to max_value.

    Returns:
        ArrayLike: the clamped value(s).
    """
    lower_knee = min_value + min_width
    upper_knee = max_value - max_width
    # An overshoot is 0 on the near side of its knee, so the tail jnp.where discards there is finite, and so is its gradient
    lower_overshoot = jnp.maximum(lower_knee - x, 0.0)
    upper_overshoot = jnp.maximum(x - upper_knee, 0.0)
    lower_decay = jnp.exp(-lower_overshoot / min_width)
    upper_decay = jnp.exp(-upper_overshoot / max_width)
    lower_tail = min_value + min_width * lower_decay
    upper_tail = max_value - max_width * upper_decay
    x_upper_clamped = jnp.where(x > upper_knee, upper_tail, x)
    x_clamped = jnp.where(x < lower_knee, lower_tail, x_upper_clamped)
    return x_clamped


def padded_relative_error(predicted: ArrayLike, target: ArrayLike, pad: float = 1.0) -> ArrayLike:
    """Relative error with a denominator padding term to avoid division by zero.

    Computes ``norm(predicted - target) / (norm(target) + pad)``.
    For scalar inputs this reduces to ``|predicted - target| / (|target| + pad)``.

    Args:
        predicted (ArrayLike): Predicted values.
        target (ArrayLike): Target (ground-truth) values.
        pad (float, optional): Additive constant in the denominator. Defaults to 1.0.

    Returns:
        ArrayLike: Scalar relative error.
    """
    return jnp.linalg.norm(predicted - target) / (jnp.linalg.norm(target) + pad)


def eigen_decompose(A: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decompose a square matrix, returning sorted eigenvalues and
    sign-normalised eigenvectors.

    Eigenvalues are sorted in descending order.  The sign of each eigenvector
    is chosen so that its first element is positive.  If *A* contains any NaN
    the function short-circuits and returns all-NaN arrays of the appropriate
    shape.

    Args:
        A: Square matrix to decompose.

    Returns:
        eigenvalues: 1-D array of eigenvalues sorted in descending order.
        V: 2-D array whose columns are the corresponding eigenvectors.
    """
    if np.isnan(A).any():
        n = A.shape[0]
        return np.full(n, np.nan), np.full((n, n), np.nan)

    eigenvalues, V = eig(A)

    # Convert to plain numpy (no-op if already numpy; handles JAX arrays).
    eigenvalues = np.asarray(eigenvalues)
    V = np.asarray(V)

    # Sort eigenvalues and V in descending order.
    sorted_indices = np.argsort(-eigenvalues)
    eigenvalues = eigenvalues[sorted_indices]
    V = V[:, sorted_indices]

    # Choose the sign of each eigenvector so that its first element is positive.
    signs = np.where(V[0, :] < 0, -1, 1)
    V = V * signs[np.newaxis, :]

    return eigenvalues, V
