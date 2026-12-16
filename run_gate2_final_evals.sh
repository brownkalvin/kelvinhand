#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if (( $# == 1 )) && [[ $1 == --sprint6 ]]; then
  exec rl_env/bin/python -u run_gate2_sprint6.py full
fi
if (( $# == 1 )) && [[ $1 == --sprint7 ]]; then
  exec rl_env/bin/python -u run_gate2_sprint7.py full
fi
if (( $# == 1 )) && [[ $1 == --sprint8 ]]; then
  exec rl_env/bin/python -u run_gate2_sprint8.py full
fi

if (( $# != 3 && $# != 4 )); then
  printf 'Usage: %s TURNU_CHECKPOINT YAW_CHECKPOINT ROLL_CHECKPOINT [INTER_TURN_RELAX_STEPS]\n' "$0" >&2
  exit 2
fi
policies=("${@:1:3}")
if (( $# == 4 )); then
  policies+=(--relax-steps "$4")
fi
exec rl_env/bin/python -u run_gate2_benchmark.py final "${policies[@]}"
