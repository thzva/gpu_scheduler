# gpuq

A job queue for a shared server with NVIDIA GPUs. Users submit commands, jobs run in submission order, and each job only sees the cards it was given.

## Install

Needs root, systemd 249+, cgroup v2, Python 3.9+ and the NVIDIA driver.

```bash
sudo bash install.sh
sudo usermod -aG gpuq-submit alice     # once per user
sudo update-initramfs -u               # Ubuntu/Debian
sudo reboot
```

After installing, ordinary users can reach the GPUs only through the queue, so `nvidia-smi` no longer works for them; they use `gpuq status` instead. Stop running GPU jobs before installing.

Daemon options (idle timeout, sampling interval, longest allowed job) are set in `gpuq.service`:

```
gpuq daemon --idle-seconds 7200 --interval 5 --max-time 7d
```

## Usage

```bash
gpuq submit --time 6h -- python train.py                  # one whole card
gpuq submit --time 2h --mem 12G -- python infer.py        # 12 GiB of one card
gpuq submit --time 1d --gpus 2 -- bash run.sh             # two cards
gpuq submit --begin "12-05 09:00" --time 4h -- python train.py

gpuq status
gpuq logs -f 7
gpuq cancel 7
```

The job runs in the directory and environment it was submitted from. Output goes to `gpuq-<id>.log`, or to `--log FILE`.

| Option | Meaning |
| --- | --- |
| `--time` | Required. Longest the job may run: `4h`, `90m`, `1d`, `2:30`. |
| `--gpus` | Number of cards, default 1. |
| `--mem` | Memory per card, e.g. `20G`. Cards are shared between jobs that set it; without it the job gets whole cards. |
| `--begin` | Start time: `12-05 09:00`, `09:00`, `+2h`. |
| `--log` | Output file. |

## How jobs are scheduled

- Jobs start in submission order. If the first job in the queue does not fit, the ones behind it wait.
- With `--begin`, the slot is reserved if that does not delay anyone already in the queue. Otherwise the job queues like any other and starts no earlier than the requested time.
- A job is stopped when it reaches `--time`, uses more memory than `--mem`, or leaves the GPU unused for 2 hours.
