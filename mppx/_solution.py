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

import equinox as eqx
from jaxtyping import ArrayLike, ScalarLike


class Solution(eqx.Module):
    """The output of a single MPPI solve step.

    Attributes
    ----------
    - `ts`: Timestamps of the planning horizon, shape `(horizon,)`.
    - `u0`: The first control of the updated sequence; the control to apply next.
    - `us`: The updated control sequence, shifted by one step to warm-start the next
      solve.
    - `y0`: The predicted state reached by applying `u0`.
    - `ys`: The state trajectory produced by rolling out the updated control sequence,
      before it's shifted, from the initial state; for `batch_solve`, the `mean_fn` of
      its rollouts.
    - `rollouts`: The state trajectories of the sampled control sequences, used to
      compute `costs`.
    - `costs`: The cost of each sampled control sequence.
    - `temperature`: The (possibly autotuned) temperature used to weight `rollouts` by
      `costs`.
    """

    ts: ArrayLike
    u0: ArrayLike
    us: ArrayLike
    y0: ArrayLike
    ys: ArrayLike
    rollouts: ArrayLike
    costs: ArrayLike
    temperature: ScalarLike
