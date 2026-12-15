#!/usr/bin/env python3
"""Evaluate Stage B1/B2 AmazingHandCubeRoll90ZeroCam checkpoints on 512 held-out episodes."""

import argparse
import functools
import json
import sys
from pathlib import Path

import jax
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry, wrapper


def eval_checkpoint(ckpt_path: Path, wrapped_env, num_envs: int, seed: int) -> dict:
  params = ppo_ckpt.load(ckpt_path.as_posix())
  sdim = int(params[0].mean["state"].shape[0])
  pdim = int(params[0].mean["privileged_state"].shape[0])
  net = ppo_networks.make_ppo_networks(
      observation_size={"state": sdim, "privileged_state": pdim},
      action_size=8,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
  )
  infer_fn = jax.jit(
      ppo_networks.make_inference_fn(net)((params[0], params[1]), deterministic=True)
  )
  state = jax.jit(wrapped_env.reset)(jax.random.split(jax.random.PRNGKey(seed), num_envs))

  @jax.jit
  def rollout_step(carry, _):
    st, key = carry
    key, ak = jax.random.split(key)
    aks = jax.random.split(ak, num_envs)
    act = jax.vmap(infer_fn)(st.obs, aks)[0]
    nst = wrapped_env.step(st, act)
    return (nst, key), (
        nst.done,
        nst.metrics["reward/success"],
        nst.metrics["dropped"],
        nst.metrics["layer_twist_deg"],
        nst.obs["privileged_state"][:, 122],
        nst.obs["privileged_state"][:, 123],
    )

  (_, _), (dones, succs, drops, twists, cube_xs, cube_ys) = jax.lax.scan(
      rollout_step, (state, jax.random.PRNGKey(seed + 1000)), None, length=200
  )
  d_np, s_np, dr_np, tw_np, x_np, y_np = map(
      np.asarray, (dones, succs, drops, twists, cube_xs, cube_ys)
  )

  first_succ, first_drop, peak_tw, settled_x, settled_y = [], [], [], [], []
  for i in range(num_envs):
    idx = np.where(d_np[:, i] > 0.5)[0]
    end = int(idx[0]) + 1 if len(idx) else 200
    succ = float(np.max(s_np[:end, i]) > 0.5)
    first_succ.append(succ)
    first_drop.append(float(np.max(dr_np[:end, i]) > 0.5))
    peak_tw.append(float(np.max(tw_np[:end, i])))
    if succ > 0.5:
      settled_x.append(float(x_np[end - 1, i]) * 1000.0)
      settled_y.append(float(y_np[end - 1, i]) * 1000.0)

  return {
      "ckpt": ckpt_path.name,
      "success_pct": round(100.0 * float(np.mean(first_succ)), 2),
      "drop_pct": round(100.0 * float(np.mean(first_drop)), 2),
      "mean_peak_twist_deg": round(float(np.mean(peak_tw)), 2),
      "p95_peak_twist_deg": round(float(np.percentile(peak_tw, 95)), 2),
      "max_peak_twist_deg": round(float(np.max(peak_tw)), 2),
      "slip45_pct": round(100.0 * float(np.mean(np.array(peak_tw) >= 45.0)), 2),
      "mean_settled_x_mm": round(float(np.mean(settled_x)), 2) if settled_x else 0.0,
      "mean_settled_abs_y_mm": round(float(np.mean(np.abs(settled_y))), 2) if settled_y else 0.0,
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--ckpt-dirs", nargs="+", type=Path, required=True)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--seed", type=int, default=2026)
  args = parser.parse_args()

  env_name = "AmazingHandCubeRoll90ZeroCam"
  env = registry.load(
      env_name, config_overrides={"impl": "warp", "naconmax": 61440, "njmax": 300}
  )
  rand_fn = registry.get_domain_randomizer(env_name)
  wrapped = wrapper.wrap_for_brax_training(
      env,
      episode_length=200,
      action_repeat=1,
      full_reset=True,
      randomization_fn=functools.partial(
          rand_fn, rng=jax.random.split(jax.random.PRNGKey(args.seed), args.num_envs)
      ),
  )

  ckpts = []
  for d in args.ckpt_dirs:
    if (d / "_METADATA").exists() or (d / "manifest.ocdbt").exists():
      ckpts.append(d)
    else:
      ckpts.extend(sorted(p for p in d.glob("0*") if p.is_dir()))

  results = []
  for ckpt in ckpts:
    res = eval_checkpoint(ckpt, wrapped, args.num_envs, args.seed + 1)
    results.append(res)
    print(json.dumps(res), flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
