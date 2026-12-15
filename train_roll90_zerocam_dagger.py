#!/usr/bin/env python3
"""Stage B1: Teacher-Student DAgger distillation for AmazingHandCubeRoll90ZeroCam (54-dim Actor)."""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry, wrapper

TEACHER_CKPT_DEFAULT = (
    "/home/kelga/robotics/logs/"
    "AmazingHandCubeRoll90Real-20261215-095112-roll90Real_palmseat_25m/"
    "checkpoints/000013107200"
)
OUT_DIR_DEFAULT = "/home/kelga/robotics/logs/AmazingHandCubeRoll90ZeroCam-dagger"


def evaluate_student(wrapped_env, s_net, s_norm, s_policy, num_envs: int, seed: int) -> dict:
  infer_fn = jax.jit(
      ppo_networks.make_inference_fn(s_net)((s_norm, s_policy), deterministic=True)
  )
  state = jax.jit(wrapped_env.reset)(jax.random.split(jax.random.PRNGKey(seed), num_envs))

  @jax.jit
  def rollout_step(carry, _):
    st, key = carry
    key, ak = jax.random.split(key)
    aks = jax.random.split(ak, num_envs)
    act = jax.vmap(infer_fn)(st.obs, aks)[0]
    nst = wrapped_env.step(st, act)
    cpos = nst.info["teacher_state"]  # unused; read true pos from privileged_state[122:125]
    del cpos
    return (nst, key), (
        nst.done,
        nst.metrics["reward/success"],
        nst.metrics["dropped"],
        nst.metrics["layer_twist_deg"],
        nst.obs["privileged_state"][:, 122],
    )

  (_, _), (dones, succs, drops, twists, cube_xs) = jax.lax.scan(
      rollout_step, (state, jax.random.PRNGKey(seed + 100)), None, length=200
  )
  d_np, s_np, dr_np, tw_np, x_np = map(np.asarray, (dones, succs, drops, twists, cube_xs))
  first_succ, first_drop, peak_tw, settled_x = [], [], [], []
  for i in range(num_envs):
    idx = np.where(d_np[:, i] > 0.5)[0]
    end = int(idx[0]) + 1 if len(idx) else 200
    succ = float(np.max(s_np[:end, i]) > 0.5)
    first_succ.append(succ)
    first_drop.append(float(np.max(dr_np[:end, i]) > 0.5))
    peak_tw.append(float(np.max(tw_np[:end, i])))
    if succ > 0.5:
      settled_x.append(float(x_np[end - 1, i]) * 1000.0)

  return {
      "success_rate": float(np.mean(first_succ)),
      "drop_rate": float(np.mean(first_drop)),
      "mean_peak_twist_deg": float(np.mean(peak_tw)),
      "p95_peak_twist_deg": float(np.percentile(peak_tw, 95)),
      "max_peak_twist_deg": float(np.max(peak_tw)),
      "mean_settled_x_mm": float(np.mean(settled_x)) if settled_x else 0.0,
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--teacher-ckpt", type=Path, default=Path(TEACHER_CKPT_DEFAULT))
  parser.add_argument("--out-dir", type=Path, default=Path(OUT_DIR_DEFAULT))
  parser.add_argument("--num-envs", type=int, default=1024)
  parser.add_argument("--episode-length", type=int, default=200)
  parser.add_argument("--epochs-per-round", type=int, default=8)
  parser.add_argument("--batch-size", type=int, default=2048)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  t0 = time.monotonic()
  env_name = "AmazingHandCubeRoll90ZeroCam"
  env_cfg = registry.get_default_config(env_name)
  env = registry.load(
      env_name, config=env_cfg, config_overrides={"impl": "warp", "naconmax": 61440, "njmax": 300}
  )
  rand_fn = registry.get_domain_randomizer(env_name)
  N = args.num_envs
  T = args.episode_length

  key = jax.random.PRNGKey(args.seed)
  key, rand_key, reset_key, init_p_key, init_v_key = jax.random.split(key, 5)
  wrapped = wrapper.wrap_for_brax_training(
      env,
      episode_length=T,
      action_repeat=1,
      full_reset=True,
      randomization_fn=functools.partial(rand_fn, rng=jax.random.split(rand_key, N)),
  )

  # Load 67-dim Teacher
  t_norm, t_policy, t_value = ppo_ckpt.load(args.teacher_ckpt.as_posix())
  t_net = ppo_networks.make_ppo_networks(
      observation_size={"state": 67, "privileged_state": 122},
      action_size=8,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
  )

  # Initialize 54-dim / 182-dim Student
  s_net = ppo_networks.make_ppo_networks(
      observation_size={"state": 54, "privileged_state": 182},
      action_size=8,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
  )
  s_policy = s_net.policy_network.init(init_p_key)
  s_value = s_net.value_network.init(init_v_key)
  s_norm = running_statistics.init_state({
      "state": jp.zeros((54,), dtype=jp.float32),
      "privileged_state": jp.zeros((182,), dtype=jp.float32),
  })

  optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
  opt_state = optimizer.init((s_policy, s_value))

  @jax.jit
  def collect_round(state, beta: float, s_norm_cur, s_pol_cur, rng_in):
    def step_fn(carry, _):
      st, rng_c = carry
      rng_c, k_mix = jax.random.split(rng_c)

      s_obs = st.obs
      t_obs_dict = {
          "state": st.info["teacher_state"],
          "privileged_state": st.obs["privileged_state"][:, :122],
      }
      t_logits = t_net.policy_network.apply(t_norm, t_policy, t_obs_dict)
      t_loc, t_scale = jp.split(t_logits, 2, axis=-1)
      t_act = jp.tanh(t_loc)

      s_logits = s_net.policy_network.apply(s_norm_cur, s_pol_cur, s_obs)
      s_loc, _ = jp.split(s_logits, 2, axis=-1)
      s_act = jp.tanh(s_loc)

      use_teacher = jax.random.bernoulli(k_mix, beta, shape=(N, 1))
      act = jp.where(use_teacher, t_act, s_act)

      nst = wrapped.step(st, act)
      trunc = nst.info.get("truncation", jp.zeros((N,), dtype=jp.float32))
      boot_val = t_net.value_network.apply(
          t_norm,
          t_value,
          {"privileged_state": nst.obs["privileged_state"][:, :122]},
      )
      return (nst, rng_c), (
          s_obs["state"],
          s_obs["privileged_state"],
          t_loc,
          t_scale,
          nst.reward,
          nst.done,
          trunc,
          nst.metrics["dropped"],
          boot_val,
      )

    (final_st, _), traj = jax.lax.scan(step_fn, (state, rng_in), None, length=T)
    return final_st, traj

  @jax.jit
  def sgd_step(params_tuple, opt_st, norm_st, batch):
    s_obs_54, s_priv_182, t_loc, t_scale, ret_tgt, mask = batch
    obs_dict = {"state": s_obs_54, "privileged_state": s_priv_182}

    def loss_fn(p_pair):
      pol_p, val_p = p_pair
      s_logits = s_net.policy_network.apply(norm_st, pol_p, obs_dict)
      s_loc, s_scale = jp.split(s_logits, 2, axis=-1)
      act_loss = jp.sum(
          optax.huber_loss(jp.tanh(s_loc), jp.tanh(t_loc), delta=0.1) * mask[:, None]
      ) / (jp.sum(mask) * 8.0 + 1e-6)
      loc_loss = jp.sum(
          optax.huber_loss(s_loc, t_loc, delta=0.5) * mask[:, None]
      ) / (jp.sum(mask) * 8.0 + 1e-6)
      target_scale = jp.minimum(t_scale, -0.5)
      scale_loss = jp.sum(
          jp.square(s_scale - target_scale) * mask[:, None]
      ) / (jp.sum(mask) * 8.0 + 1e-6)

      s_val = s_net.value_network.apply(norm_st, val_p, obs_dict)
      val_loss = optax.huber_loss(s_val, ret_tgt, delta=10.0).mean()
      total = act_loss + 0.25 * loc_loss + 0.10 * scale_loss + 0.05 * val_loss
      return total, (act_loss, val_loss)

    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params_tuple)
    updates, new_opt = optimizer.update(grads, opt_st, params_tuple)
    new_params = optax.apply_updates(params_tuple, updates)
    return new_params, new_opt, loss, aux

  betas = [1.0, 0.75, 0.50, 0.25, 0.10, 0.0, 0.0]
  env_state = jax.jit(wrapped.reset)(jax.random.split(reset_key, N))

  replay_54 = []
  replay_182 = []
  replay_tloc = []
  replay_tscale = []
  replay_ret = []
  replay_mask = []
  max_replay_rounds = 4

  print(f"Starting DAgger distillation: {len(betas)} rounds x ({T}x{N}) = {len(betas)*T*N:,} steps", flush=True)
  for r_idx, beta in enumerate(betas, start=1):
    key, k_col, k_shuf = jax.random.split(key, 3)
    env_state, traj = collect_round(env_state, float(beta), s_norm, s_policy, k_col)
    s54, s182, tloc, tscale, rews, dones, truncs, drops, boot_vals = map(np.asarray, traj)

    # Compute discounted returns backward & mask out transitions from dropped episodes
    rets = np.zeros_like(rews, dtype=np.float32)
    mask = np.ones_like(rews, dtype=np.float32)
    next_ret = boot_vals[-1].astype(np.float32)
    ep_dropped = np.zeros(N, dtype=bool)
    for t in range(T - 1, -1, -1):
      boot = np.where(truncs[t] > 0.5, boot_vals[t], 0.0)
      next_ret = rews[t] + 0.99 * np.where(dones[t] > 0.5, boot, next_ret)
      rets[t] = next_ret

      # Mark entire episode segment ending in a drop as invalid for actor imitation
      ep_dropped = np.where(dones[t] > 0.5, drops[t] > 0.5, ep_dropped)
      mask[t] = (~ep_dropped).astype(np.float32)

    flat_54 = s54.reshape(-1, 54)
    flat_182 = s182.reshape(-1, 182)
    flat_tloc = tloc.reshape(-1, 8)
    flat_tscale = tscale.reshape(-1, 8)
    flat_ret = rets.reshape(-1)
    flat_mask = mask.reshape(-1)

    # Update running statistics from freshly collected transitions
    s_norm = running_statistics.update(
        s_norm, {"state": jp.asarray(flat_54), "privileged_state": jp.asarray(flat_182)}
    )

    replay_54.append(flat_54)
    replay_182.append(flat_182)
    replay_tloc.append(flat_tloc)
    replay_tscale.append(flat_tscale)
    replay_ret.append(flat_ret)
    replay_mask.append(flat_mask)
    if len(replay_54) > max_replay_rounds:
      replay_54.pop(0)
      replay_182.pop(0)
      replay_tloc.pop(0)
      replay_tscale.pop(0)
      replay_ret.pop(0)
      replay_mask.pop(0)

    buf_54 = np.concatenate(replay_54, axis=0)
    buf_182 = np.concatenate(replay_182, axis=0)
    buf_tloc = np.concatenate(replay_tloc, axis=0)
    buf_tscale = np.concatenate(replay_tscale, axis=0)
    buf_ret = np.concatenate(replay_ret, axis=0)
    buf_mask = np.concatenate(replay_mask, axis=0)

    n_samples = buf_54.shape[0]
    bs = args.batch_size
    n_batches = n_samples // bs
    np_rng = np.random.default_rng(args.seed + r_idx)

    last_act_loss, last_val_loss = 0.0, 0.0
    for _ in range(args.epochs_per_round):
      perm = np_rng.permutation(n_samples)
      for b in range(n_batches):
        idx = perm[b * bs : (b + 1) * bs]
        batch = (
            jp.asarray(buf_54[idx]),
            jp.asarray(buf_182[idx]),
            jp.asarray(buf_tloc[idx]),
            jp.asarray(buf_tscale[idx]),
            jp.asarray(buf_ret[idx]),
            jp.asarray(buf_mask[idx]),
        )
        (s_policy, s_value), opt_state, _, (al, vl) = sgd_step(
            (s_policy, s_value), opt_state, s_norm, batch
        )
        last_act_loss = float(al)
        last_val_loss = float(vl)

    succ_cnt = float(np.sum((dones > 0.5) & (drops < 0.5) & (truncs < 0.5)))
    drop_cnt = float(np.sum(drops > 0.5))
    ep_tot = max(1.0, succ_cnt + drop_cnt + float(np.sum(truncs > 0.5)))
    print(
        f"Round {r_idx}/{len(betas)} (beta={beta:.2f}) | "
        f"rollout succ={100*succ_cnt/ep_tot:.1f}% drop={100*drop_cnt/ep_tot:.1f}% | "
        f"act_loss={last_act_loss:.4f} val_loss={last_val_loss:.3f} | "
        f"elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )

  # Evaluate deterministically on 512 episodes (DR=True)
  eval_wrapped = wrapper.wrap_for_brax_training(
      env,
      episode_length=T,
      action_repeat=1,
      full_reset=True,
      randomization_fn=functools.partial(rand_fn, rng=jax.random.split(jax.random.PRNGKey(999), 512)),
  )
  metrics = evaluate_student(eval_wrapped, s_net, s_norm, s_policy, num_envs=512, seed=777)
  print(f"Stage B1 Deterministic Eval (N=512, DR=True): {json.dumps(metrics)}", flush=True)

  # Save official Brax Orbax checkpoint compatible with train_jax_ppo.py & solve_sim.py
  ckpt_root = args.out_dir / "checkpoints"
  ckpt_root.mkdir(parents=True, exist_ok=True)
  with (ckpt_root / "config.json").open("w", encoding="utf-8") as fp:
    json.dump(env_cfg.to_dict(), fp, indent=4)

  ckpt_factory = functools.partial(
      ppo_networks.make_ppo_networks,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
  )
  ckpt_cfg = ppo_ckpt.network_config(
      observation_size={"state": 54, "privileged_state": 182},
      action_size=8,
      normalize_observations=True,
      network_factory=ckpt_factory,
  )
  ppo_ckpt.save(ckpt_root, 1, (s_norm, s_policy, s_value), ckpt_cfg)
  print(f"Saved DAgger checkpoint to {ckpt_root / '000000000001'}", flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
