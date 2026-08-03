# Copyright 2026, Laboratory for Robotics and Applied Mechanics
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import jax
import jax.numpy as jnp
from jaxtyping import Array


def _savgol_coeffs(window_size: int, poly_order: int):
    if window_size % 2 == 0:
        raise ValueError("`window_size` must be odd")
    if poly_order >= window_size:
        raise ValueError("`poly_order` must be less than `window_size`")

    half_window = (window_size - 1) // 2
    indices = jnp.arange(-half_window, half_window + 1)
    A = jnp.vander(indices, N=poly_order + 1, increasing=True)
    coeffs = jnp.linalg.pinv(A)[0]

    return coeffs[::-1]


def savgol(x: Array, window_size: int, poly_order: int):
    """Smooth `x` with a Savitzky-Golay filter along its leading axis.

    Parameters
    ----------
    - `x`: Signal to filter. Filtering is applied along axis 0; any trailing axes are
      treated as independent channels.
    - `window_size`: Number of samples in the filter window; must be odd.
    - `poly_order`: Order of the polynomial fit within each window; must be less than
      `window_size`.

    Returns
    -------
    - `Array`: The filtered signal, the same shape as `x`.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> from reflex.filters import savgol
    >>> x = jnp.linspace(0.0, 1.0, 50) ** 2 + jr.normal(jr.key(0), (50,)) * 0.01
    >>> smoothed = savgol(x, window_size=7, poly_order=2)
    >>> smoothed.shape
    (50,)
    """
    half_window = window_size // 2
    padding = [(half_window, half_window)] + [(0, 0)] * (x.ndim - 1)
    x_padded = jnp.pad(x, pad_width=padding, mode="reflect")
    coeffs = _savgol_coeffs(window_size, poly_order)

    if x.ndim == 1:
        return jnp.convolve(x_padded, coeffs, mode="valid")

    conv1d = lambda signal: jnp.convolve(signal, coeffs, mode="valid")
    return jax.vmap(conv1d, in_axes=-1, out_axes=-1)(x_padded)
