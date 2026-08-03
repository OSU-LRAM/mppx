# reflex

`reflex` implements Model Predictive Path Integral (MPPI) control using
JAX and Equinox. The main features of `reflex` include:

- MPPI control via `solve`, for deterministic dynamics models
- `batch_solve`, for stochastic or ensemble dynamics models
- JIT-compiled solvers built on JAX and Equinox
- Automatic temperature tuning via effective sample size
- Control-sequence smoothing, including a built-in Savitzky-Golay filter

## Installation

`reflex` can be installed using pip or uv,

```bash
# pip installation
pip install git+https://github.com/OSU-LRAM/reflex.git

# uv installation
uv pip install git+https://github.com/OSU-LRAM/reflex.git

# or add to your uv project using
uv add git+ssh://git@github.com/OSU-LRAM/reflex.git
```

## Usage

```python
import jax.numpy as jnp
import jax.random as jr
from reflex import solve

def model(ts, y0, us, dt):
    return y0 + jnp.cumsum(us, axis=0) * dt

def cost_fn(t, y, u, args):
    return jnp.sum(y**2) + jnp.sum(u**2)

min_us, max_us = -jnp.ones(2), jnp.ones(2)
cov = jnp.eye(2) * 0.1

solution = solve(
    model, 0.0, jnp.zeros(2), min_us, max_us, cov, cost_fn,
    horizon=5, num_samples=20, key=jr.key(0),
)
```

`solution` is a `Solution` instance containing the next control to apply
(`u0`), the updated control sequence (`us`), the predicted next state
(`y0`), and diagnostics from the solve (`ys`, `rollouts`, `costs`,
`temperature`).

## References

G. Williams, P. Drews, B. Goldfain, J. M. Rehg and E. A. Theodorou,
"Information-Theoretic Model Predictive Control: Theory and Applications to
Autonomous Driving," in IEEE Transactions on Robotics, vol. 34, no. 6,
pp. 1603-1622, 2018.

## License

`reflex` is released under the MIT license.
