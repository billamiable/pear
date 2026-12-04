#!/usr/bin/env bash
# This command keeps JSON on stdout. Diagnostics go to the supplied log or stderr.
set -euo pipefail
family=$1
log=$2
code=$(cd "$(dirname "$0")/../.." && pwd -P)
case "$family" in
  libero)
    : "${LIBERO_WORK:?set LIBERO_WORK to the installed PEAR work directory}"
    export LIBERO_PYTHON="$LIBERO_WORK/envs/libero/bin/python"
    export LIBERO_MESA_DIR="$LIBERO_WORK/envs/mesa"
    export LIBERO_CONFIG_PATH="$LIBERO_WORK/envs/libero/etc/libero"
    export PYTHONPATH="$code"
    exec "$LIBERO_PYTHON" -u "$code/scripts/profile/closed_loop_sim.py" libero --log "$log"
    ;;
  robodojo)
    gpu=${3:?provide the host GPU index}
    : "${ROBO_ASSETS:?set ROBO_ASSETS to the materialized RoboDojo Assets directory}"
    : "${ROBO_EXTS:?set ROBO_EXTS to the compatible Kit extensions directory}"
    run_name="pear-followup-g$gpu-$(basename "$(dirname "$log")")"
    mkdir -p "$(dirname "$log")"
    pci=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader | tr '[:upper:]' '[:lower:]' | cut -c 5-)
    card=$(readlink -f "/dev/dri/by-path/pci-$pci-card")
    render=$(readlink -f "/dev/dri/by-path/pci-$pci-render")
    test -c "$card" && test -c "$render"
    nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<=4{ok=1}END{exit !ok}'
    exec docker run --rm -i --name "$run_name" --gpus "device=$gpu" --device "$card" --device "$render" \
      --cpus 12 --memory 64g --shm-size 8g \
      -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES \
      -e VK_DRIVER_FILES=/profile-nvidia-icd.json -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 \
      -e PYTHONPATH=/code:/workspace/RoboDojo:/workspace/RoboDojo/XPolicyLab -e "PROFILE_ASSETS=$ROBO_ASSETS" \
      -v /usr/share/vulkan/icd.d/nvidia_icd.json:/profile-nvidia-icd.json:ro \
      -v "$ROBO_ASSETS:$ROBO_ASSETS:ro" -v "$code:/code:ro" -v "$ROBO_EXTS:/kit-exts:ro" \
      -v "$(dirname "$log"):/profile-out" "${ROBO_IMAGE:-robodojo:cuda12.8}" bash -c '
      set -eu
      mkdir Assets
      for p in "$PROFILE_ASSETS"/*; do if [ "${p##*/}" != Robots ]; then ln -s "$p" Assets/; fi; done
      cp -aL "$PROFILE_ASSETS/Robots" Assets/Robots
      python utils/update_embodiment_config_path.py >&2
      test -s Assets/Robots/x5/curobo.yml
      exec timeout -k 20s 3h python -u /code/scripts/profile/closed_loop_sim.py robodojo --log "/profile-out/$1"
    ' _ "$(basename "$log")"
    ;;
  *) echo "unknown simulator: $family" >&2; exit 2 ;;
esac
