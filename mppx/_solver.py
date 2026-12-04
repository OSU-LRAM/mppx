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

from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optimistix as optx
from jaxtyping import Array, PRNGKeyArray, PyTree, ScalarLike

from ._solution import Solution

type Args = PyTree[Any]


def _compute_weights(costs: Array, temp: ScalarLike) -> Array:
    scaled_costs = (costs - jnp.min(costs)) / temp
    weights = jnp.exp(-scaled_costs)
    return weights / jnp.sum(weights)


def _ess_objective(temp: ScalarLike, costs: Array, ratio: ScalarLike):
    weights = _compute_weights(costs, temp)
    ess = 1.0 / jnp.sum(weights**2)
    ess_ratio = ess / len(costs)
    return ess_ratio - ratio


def _ess(
    costs: Array,
    min_temp: ScalarLike,
    max_temp: ScalarLike,
    initial_guess: ScalarLike,
    ratio: ScalarLike = 0.1,
):
    fn = lambda t, _: _ess_objective(t, costs, ratio)
    solver = optx.Bisection(rtol=1e-2, atol=1e-2)
    opts = {"lower": min_temp, "upper": max_temp}
    result = optx.root_find(fn, solver, initial_guess, options=opts)
    return result.value


def _sample_controls(
    key: PRNGKeyArray,
    warm_start: Array | None,
    min_us: Array,
    max_us: Array,
    cov: Array,
    horizon: int,
    num_samples: int,
    exploration_rate: float,
):
    keys = jr.split(key)
    zero_mean = jnp.zeros(min_us.shape[-1])

    if warm_start is None:
        us = jr.multivariate_normal(keys[0], zero_mean, cov, (horizon,))
        us = jnp.clip(us, min_us, max_us)
    else:
        us = warm_start

    noise = jr.multivariate_normal(keys[1], zero_mean, cov, (num_samples, horizon))
    nominal_index = int(num_samples * (1 - exploration_rate))
    vs = jnp.concatenate([us + noise[:nominal_index], noise[nominal_index:]])
    vs = jnp.clip(vs, min_us, max_us)
    clip_noise = vs - us

    return us, vs, clip_noise


def _rollout_cost(
    y: Array,
    u: Array,
    ts: Array,
    cost_fn: Callable,
    terminal_cost_fn: Callable,
    args: Args | None,
):
    axes = (0, 0, 0, None)
    stage_costs = jax.vmap(cost_fn, in_axes=axes)(ts[:-1], y[:-1], u[:-1], args)
    terminal_cost = terminal_cost_fn(ts[-1], y[-1], u[-1], args)
    return jnp.sum(stage_costs, axis=0) + terminal_cost


def _update(
    us: Array,
    clip_noise: Array,
    costs: Array,
    min_us: Array,
    max_us: Array,
    temp: ScalarLike,
    autotune_temp: bool,
    min_temp: ScalarLike,
    max_temp: ScalarLike,
    ess_ratio: ScalarLike,
    smoothing_fn: Callable | None,
):
    if autotune_temp:
        temp = _ess(costs, min_temp, max_temp, temp, ess_ratio)

    weights = _compute_weights(costs, temp)
    weights = jnp.expand_dims(weights, axis=(1, 2))

    u_next = us + jnp.sum(weights * clip_noise, axis=0)
    u_next = jnp.clip(u_next, min_us, max_us)

    if smoothing_fn is not None:
        u_next = smoothing_fn(u_next)

    u_opt = u_next
    u0 = u_next[0]
    u_next = jnp.roll(u_next, -1, axis=0)
    u_next = u_next.at[-1].set(u_next[-2])  # keep last element unchanged

    return u0, u_opt, u_next, temp


@eqx.filter_jit
def solve(
    model: Callable,
    t0: ScalarLike,
    y0: Array,
    min_us: Array,
    max_us: Array,
    cov: Array,
    cost_fn: Callable,
    warm_start: Array | None = None,
    temp: ScalarLike = 1.0,
    step_size: ScalarLike = 0.05,
    horizon: int = 40,
    num_samples: int = 1000,
    terminal_cost_fn: Callable | None = None,
    smoothing_fn: Callable | None = None,
    autotune_temp: bool = False,
    min_temp: ScalarLike = 0.01,
    max_temp: ScalarLike = 10.0,
    ess_ratio: ScalarLike = 0.1,
    exploration_rate: float = 0.1,
    args: Args | None = None,
    *,
    key: PRNGKeyArray,
):
    """Run one MPPI solve step to update the control sequence.

    For additional information, please see the referenced paper,

    "Information-Theoretic Model Predictive Control: Theory and Applications to
    Autonomous Driving", Grady Williams, Paul Drews, Brian Goldfain, James M. Rehg,
    Evangelos A. Theodorou.

    Parameters
    ----------
    - `model`: Deterministic dynamics model, called as `model(ts, y0, us, step_size)`,
      returning the rolled-out state trajectory with leading dimension `horizon`.
    - `t0`: Initial time of the planning horizon.
    - `y0`: Initial state.
    - `min_us`: Elementwise lower bound on the controls.
    - `max_us`: Elementwise upper bound on the controls.
    - `cov`: Covariance of the control-sampling noise, shape `(action_dim, action_dim)`.
    - `cost_fn`: Stage cost, called as `cost_fn(t, y, u, args)` and returning a scalar.
    - `warm_start`: Control sequence to sample around; if `None`, controls are sampled
      from a zero-mean Gaussian.
    - `temp`: Temperature used to weight sampled rollouts by cost; used as the initial
      guess when `autotune_temp` is `True`.
    - `step_size`: Integration step size passed to `model`.
    - `horizon`: Number of steps in the planning horizon.
    - `num_samples`: Number of control sequences sampled per solve.
    - `terminal_cost_fn`: Cost evaluated on the final state and control; defaults to
      `cost_fn`.
    - `smoothing_fn`: Optional filter applied to the updated control sequence before
      it's returned.
    - `autotune_temp`: If `True`, choose `temp` to hit `ess_ratio` instead of using the
      given value.
    - `min_temp`: Lower bound used when autotuning `temp`.
    - `max_temp`: Upper bound used when autotuning `temp`.
    - `ess_ratio`: Target effective-sample-size ratio used when autotuning `temp`.
    - `exploration_rate`: Fraction of `num_samples` drawn from the zero-mean noise
      distribution rather than around `warm_start`.
    - `args`: Extra arguments forwarded to `cost_fn` and `terminal_cost_fn`.
    - `key`: PRNG key used to sample controls and roll out the model.

    Returns
    -------
    - The solver solution. See `Solution` for a description of the included fields.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> from stix import solve
    >>>
    >>> def model(ts, y0, us, dt):
    ...     return y0 + jnp.cumsum(us, axis=0) * dt
    >>>
    >>> def cost_fn(t, y, u, args):
    ...     return jnp.sum(y**2) + jnp.sum(u**2)
    >>>
    >>> min_us, max_us = -jnp.ones(2), jnp.ones(2)
    >>> cov = jnp.eye(2) * 0.1
    >>> solution = solve(
    ...     model, 0.0, jnp.zeros(2), min_us, max_us, cov, cost_fn,
    ...     horizon=5, num_samples=20, key=jr.key(0),
    ... )
    >>> solution.us.shape
    (5, 2)
    """
    us, vs, clip_noise = _sample_controls(
        key,
        warm_start,
        min_us,
        max_us,
        cov,
        horizon,
        num_samples,
        exploration_rate,
    )

    ts = t0 + jnp.arange(horizon) * step_size
    ys = jax.vmap(model, in_axes=(None, None, 0, None))(ts, y0, vs, step_size)

    if terminal_cost_fn is None:
        terminal_cost_fn = cost_fn

    ts = cast(Array, ts)
    cost_fn_ = lambda y, u: _rollout_cost(y, u, ts, cost_fn, terminal_cost_fn, args)
    costs = jax.vmap(cost_fn_)(ys, vs)

    u0, u_opt, u_next, temp = _update(
        us,
        clip_noise,
        costs,
        min_us,
        max_us,
        temp,
        autotune_temp,
        min_temp,
        max_temp,
        ess_ratio,
        smoothing_fn,
    )

    preds = model(ts, y0, u_opt, step_size)
    y0 = preds[1]

    return Solution(ts, u0, u_next, y0, preds, ys, costs, temp)


@eqx.filter_jit
def batch_solve(
    model: Callable,
    t0: ScalarLike,
    y0: Array,
    min_us: Array,
    max_us: Array,
    cov: Array,
    cost_fn: Callable,
    warm_start: Array | None = None,
    temp: ScalarLike = 1.0,
    step_size: ScalarLike = 0.05,
    horizon: int = 40,
    num_samples: int = 1000,
    num_subsamples: int = 10,
    terminal_cost_fn: Callable | None = None,
    reduce_fn: Callable | None = None,
    mean_fn: Callable | None = None,
    smoothing_fn: Callable | None = None,
    autotune_temp: bool = False,
    min_temp: ScalarLike = 0.01,
    max_temp: ScalarLike = 10.0,
    ess_ratio: ScalarLike = 0.1,
    exploration_rate: float = 0.1,
    args: Args | None = None,
    *,
    key: PRNGKeyArray,
):
    """Run one MPPI solve step, scoring each control sample over multiple stochastic
    rollouts.

    Parameters
    ----------
    - `model`: Dynamics model that produces `num_subsamples` independent rollouts per
      sampled control sequence, called as `model(key, ts, y0, us, num_subsamples,
      step_size)` and returning `num_subsamples` rolled-out state trajectories with
      leading shape `(num_subsamples, horizon)`.
    - `t0`: Initial time of the planning horizon.
    - `y0`: Initial state.
    - `min_us`: Elementwise lower bound on the controls.
    - `max_us`: Elementwise upper bound on the controls.
    - `cov`: Covariance of the control-sampling noise, shape `(action_dim, action_dim)`.
    - `cost_fn`: Stage cost, called as `cost_fn(t, y, u, args)` and returning a scalar
      or an array of cost components.
    - `warm_start`: Control sequence to sample around; if `None`, controls are sampled
      from a zero-mean Gaussian.
    - `temp`: Temperature used to weight sampled rollouts by cost; used as the initial
      guess when `autotune_temp` is `True`.
    - `step_size`: Integration step size passed to `model`.
    - `horizon`: Number of steps in the planning horizon.
    - `num_samples`: Number of control sequences sampled per solve.
    - `num_subsamples`: Number of rollouts `model` produces per control sample.
    - `terminal_cost_fn`: Cost evaluated on the final state and control; defaults to
      `cost_fn`.
    - `reduce_fn`: Combines the total costs of a control sample's rollouts, with shape
      `(num_subsamples, *cost_shape)`, into its scalar cost; defaults to their mean,
      summed over the cost components.
    - `mean_fn`: Combines the optimal control sequence's rollouts, with shape
      `(num_subsamples, horizon, state_dim)`, into the returned trajectory; defaults to
      the elementwise mean. States on a manifold need their own mean.
    - `smoothing_fn`: Optional filter applied to the updated control sequence before
      it's returned.
    - `autotune_temp`: If `True`, choose `temp` to hit `ess_ratio` instead of using the
      given value.
    - `min_temp`: Lower bound used when autotuning `temp`.
    - `max_temp`: Upper bound used when autotuning `temp`.
    - `ess_ratio`: Target effective-sample-size ratio used when autotuning `temp`.
    - `exploration_rate`: Fraction of `num_samples` drawn from the zero-mean noise
      distribution rather than around `warm_start`.
    - `args`: Extra arguments forwarded to `cost_fn` and `terminal_cost_fn`.
    - `key`: PRNG key used to sample controls and roll out the model.

    Returns
    -------
    - The solver solution. See `Solution` for a description of the included fields.
      Note that, unlike `solve`, `rollouts` has an extra `num_subsamples` axis after the
      leading `num_samples` axis.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> from stix import batch_solve
    >>>
    >>> def sde_model(key, ts, y0, us, num_subsamples, dt):
    ...     def rollout(k):
    ...         noise = jr.normal(k, us.shape) * 0.01
    ...         return y0 + jnp.cumsum(us + noise, axis=0) * dt
    ...     return jax.vmap(rollout)(jr.split(key, num_subsamples))
    >>>
    >>> def cost_fn(t, y, u, args):
    ...     return jnp.sum(y**2) + jnp.sum(u**2)
    >>>
    >>> min_us, max_us = -jnp.ones(2), jnp.ones(2)
    >>> cov = jnp.eye(2) * 0.1
    >>> solution = batch_solve(
    ...     sde_model, 0.0, jnp.zeros(2), min_us, max_us, cov, cost_fn,
    ...     horizon=5, num_samples=20, num_subsamples=4, key=jr.key(0),
    ... )
    >>> solution.rollouts.shape
    (20, 4, 5, 2)
    """
    keys = jr.split(key)
    us, vs, clip_noise = _sample_controls(
        keys[0],
        warm_start,
        min_us,
        max_us,
        cov,
        horizon,
        num_samples,
        exploration_rate,
    )

    ts = t0 + jnp.arange(horizon) * step_size
    axes = (None, None, None, 0, None, None)
    ys = jax.vmap(model, in_axes=axes)(keys[1], ts, y0, vs, num_subsamples, step_size)

    if terminal_cost_fn is None:
        terminal_cost_fn = cost_fn

    ts = cast(Array, ts)
    if reduce_fn is None:
        reduce_fn = lambda totals: jnp.sum(jnp.mean(totals, axis=0))

    cost_fn_ = lambda y, u: _rollout_cost(y, u, ts, cost_fn, terminal_cost_fn, args)
    totals = jax.vmap(jax.vmap(cost_fn_, in_axes=(0, None)))(ys, vs)
    costs = jax.vmap(reduce_fn)(totals)

    u0, u_opt, u_next, temp = _update(
        us,
        clip_noise,
        costs,
        min_us,
        max_us,
        temp,
        autotune_temp,
        min_temp,
        max_temp,
        ess_ratio,
        smoothing_fn,
    )

    if mean_fn is None:
        mean_fn = lambda ys: jnp.mean(ys, axis=0)

    next_ys = mean_fn(model(keys[1], ts, y0, u_opt, num_subsamples, step_size))
    y0 = next_ys[1]

    return Solution(ts, u0, u_next, y0, next_ys, ys, costs, temp)
