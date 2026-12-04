#!/bin/bash
set -euo pipefail

if [[ $EUID != 0 ]]; then
    echo "Run this installer as root on the dedicated GPU server." >&2
    exit 1
fi

export PATH=/usr/sbin:/usr/bin:/sbin:/bin
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for program in /usr/bin/python3 /usr/bin/nvidia-smi /usr/bin/nvidia-modprobe /usr/sbin/modprobe; do
    if [[ ! -x $program ]]; then
        echo "Required executable missing: $program" >&2
        exit 1
    fi
done

if [[ ! -f /sys/fs/cgroup/cgroup.controllers ]] || [[ $(ps -p 1 -o comm=) != systemd ]]; then
    echo "Requires systemd as PID 1, with unified cgroup v2." >&2
    exit 1
fi
/usr/bin/python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))'
/usr/bin/python3 -I -B -c '
import runpy
import subprocess
import sys

system = runpy.run_path(sys.argv[1])["System"]
try:
    gpus, _ = system.parse_xml(subprocess.check_output(
        ["/usr/bin/nvidia-smi", "-q", "-x"], text=True, timeout=10))
    if any(gpu["util"] is None for gpu in gpus.values()):
        raise RuntimeError("every GPU requires utilization metrics and MIG disabled")
    system.parse_pmon(subprocess.check_output(
        ["/usr/bin/nvidia-smi", "pmon", "-c", "1", "-s", "u"], text=True, timeout=15))
except Exception as exc:
    sys.exit(f"GPU check failed: {exc}")
' "$base/gpuq.py"

for group in gpuq-submit gpuq-device; do
    if ! getent group "$group" >/dev/null; then
        groupadd --system "$group"
    fi
done
device_gid=$(getent group gpuq-device | cut -d: -f3)

install -D -o root -g root -m 0755 "$base/gpuq.py" /usr/local/bin/gpuq
install -D -o root -g root -m 0644 "$base/gpuq.service" /etc/systemd/system/gpuq.service
printf 'options nvidia NVreg_DeviceFileUID=0 NVreg_DeviceFileGID=%s NVreg_DeviceFileMode=0660\n' \
    "$device_gid" > /etc/modprobe.d/90-gpuq.conf
cat > /etc/udev/rules.d/72-gpuq-nvidia.rules <<'RULES'
KERNEL=="nvidia[0-9]*|nvidiactl|nvidia-uvm|nvidia-uvm-tools", TAG-="uaccess", OWNER:="root", GROUP:="gpuq-device", MODE:="0660"
RULES
chmod a-s /usr/bin/nvidia-modprobe
systemctl daemon-reload
systemctl enable gpuq.service
echo "Installed gpuq. Add users to gpuq-submit, rebuild initramfs if needed, then reboot."
