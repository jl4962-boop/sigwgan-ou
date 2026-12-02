#!/usr/bin/env bash
# Part 3 pipeline for a fresh Colab (or any CUDA) machine. Run from the repository root:
#
#   bash scripts/run_part3_colab.sh setup    # versions, data + checksum check, tests, smoke/timing runs
#   bash scripts/run_part3_colab.sh sweep    # tuning stages + final 3-seed training, main and slow in parallel
#   bash scripts/run_part3_colab.sh plots    # figures/part3 + results archive part3_outputs.zip
#
# Everything is resumable: finished runs (history.json present) are skipped.
set -euo pipefail
phase="${1:?usage: run_part3_colab.sh setup|sweep|plots}"
N_STEPS="${N_STEPS:-2000}"        # tuning stages
FINAL_STEPS="${FINAL_STEPS:-3000}" # final 3-seed training
mkdir -p logs results/part3

case "$phase" in
setup)
  nvidia-smi || echo "no GPU visible"
  python - <<'EOF'
import sys, torch, numpy, scipy, matplotlib
print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", numpy.__version__,
      "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
  python -m scripts.generate_ou_data
  python - <<'EOF'
# SHA-256 prefixes published in the Part 1 hand-off (docs/part1_ou_data.md, section 6).
import json
expected = {("main", "train"): "42437c0c242d08d2", ("main", "val"): "0d1fe76d528678f1",
            ("main", "test"): "fe9ebfb0bc5db155", ("slow", "train"): "82da71db9a47bd7b",
            ("slow", "val"): "c0c5d365309c7178", ("slow", "test"): "34596b80242b1f78"}
ok = True
for (cfg, split), prefix in expected.items():
    got = json.load(open(f"data/ou/{cfg}/meta.json"))["splits"][split]["sha256"]
    print(f"{cfg}/{split}: {'OK' if got.startswith(prefix) else 'MISMATCH ' + got[:16]}")
    ok &= got.startswith(prefix)
print("data identical to Part 1" if ok else "WARNING: data differ from Part 1 hand-off")
EOF
  python -m pytest -q 2>&1 | tee logs/pytest.log | tail -n 25
  # Smoke / timing (300 steps): fast tree signature vs Part 2 sequential signature at the
  # Part 2 default objective (batch 1024), and the most expensive tuning setting (batch 8192).
  P2="--depth 3 --no-normalise --dyadic-levels 0 --batch-size 1024"   # the plain Part 2 loss
  python -m scripts.train_generator --config main --n-steps 300 $P2 \
    --out results/part3/smoke/main_d3_fast --quiet | tee logs/smoke_d3_fast.json
  python -m scripts.train_generator --config main --n-steps 300 $P2 --slow-signature \
    --out results/part3/smoke/main_d3_part2sig --quiet | tee logs/smoke_d3_part2sig.json
  python -m scripts.train_generator --config main --n-steps 300 --batch-size 8192 --depth 5 \
    --normalise --dyadic-levels 3 --out results/part3/smoke/main_d5_norm_q3_b8192 --quiet \
    | tee logs/smoke_d5_norm_q3_b8192.json
  ;;
sweep)
  python -m scripts.tune_generator --config main --stage all --n-steps "$N_STEPS" --final-n-steps "$FINAL_STEPS" --verbose > logs/tune_main.log 2>&1 &
  pid_main=$!
  python -m scripts.tune_generator --config slow --stage all --n-steps "$N_STEPS" --final-n-steps "$FINAL_STEPS" --verbose > logs/tune_slow.log 2>&1 &
  pid_slow=$!
  status=0
  wait "$pid_main" || status=1
  wait "$pid_slow" || status=1
  grep -E "selected|final:|^   " logs/tune_main.log logs/tune_slow.log || true
  python -m scripts.summarize_runs models/part3/*/seed*/history.json --full
  exit "$status"
  ;;
plots)
  python -m scripts.plot_part3 --configs main slow
  rm -f part3_outputs.zip
  zip -qr part3_outputs.zip results/part3 models/part3 figures/part3 logs -x "*.pyc"
  ls -la part3_outputs.zip
  ;;
*)
  echo "unknown phase $phase"; exit 2 ;;
esac
