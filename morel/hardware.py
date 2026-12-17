"""Universal hardware auto-profiler, RAM-tier sizer, power/idle monitor, and local model discovery."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil


@dataclass
class DiscoveredModel:
    id: str
    name: str
    path: str
    backend: str  # "mlx" | "hf" | "ollama" | "gguf"
    size_gb: float
    quantization: str
    architecture: str
    lora_supported: bool
    source: str  # "local-cache" | "hf-cache" | "ollama" | "custom"


@dataclass
class HardwareTier:
    tier_id: str
    label: str
    min_memory_gb: int
    recommended_model_mlx: str
    recommended_model_cuda: str
    recommended_model_ollama: str
    lora_rank: int
    lora_layers: int
    lora_batch_size: int
    lora_max_seq_len: int
    grad_checkpoint: bool
    notes: str
    max_kv_size: int = 4096


@dataclass
class HardwareProfile:
    hostname: str
    os_name: str
    os_version: str
    arch: str
    cpu_brand: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    accelerator: str  # "apple-metal" | "nvidia-cuda" | "amd-rocm" | "cpu"
    accelerator_name: str
    unified_memory: bool
    total_ram_gb: float
    available_ram_gb: float
    vram_gb: float
    effective_ai_memory_gb: float
    disk_free_gb: float
    on_ac_power: bool
    battery_percent: float | None
    cpu_percent: float
    memory_percent: float
    idle_seconds: float | None
    lan_ip: str | None
    tailscale_ip: str | None
    preferred_backend: str  # "mlx" | "cuda-peft" | "openai-compat"
    dream_backend: str  # "mlx-lora" | "cuda-qlora" | "distill-only"
    capabilities: dict[str, bool] = field(default_factory=dict)
    tier: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HARDWARE_TIERS: list[HardwareTier] = [
    HardwareTier(
        tier_id="compact-8gb",
        label="Compact Laptop (8 GB)",
        min_memory_gb=0,
        recommended_model_mlx="mlx-community/Qwen2.5-3B-Instruct-4bit",
        recommended_model_cuda="Qwen/Qwen2.5-3B-Instruct",
        recommended_model_ollama="qwen2.5:3b",
        lora_rank=4,
        lora_layers=4,
        lora_batch_size=1,
        lora_max_seq_len=512,
        grad_checkpoint=True,
        notes="Lightweight 3B 4-bit inference + low-rank gradient-checkpointed nightly LoRA.",
        max_kv_size=2048,
    ),
    HardwareTier(
        tier_id="everyday-16gb",
        label="Everyday Machine (16 GB)",
        min_memory_gb=14,
        recommended_model_mlx="mlx-community/Qwen2.5-7B-Instruct-4bit",
        recommended_model_cuda="Qwen/Qwen2.5-7B-Instruct",
        recommended_model_ollama="qwen2.5:7b",
        lora_rank=8,
        lora_layers=8,
        lora_batch_size=1,
        lora_max_seq_len=1024,
        grad_checkpoint=True,
        notes="Sweet spot for M1-M5 MacBooks and 12-16 GB GPUs with crisp 7B/8B local dreaming.",
        max_kv_size=4096,
    ),
    HardwareTier(
        tier_id="pro-32gb",
        label="Pro Workstation (24-36 GB)",
        min_memory_gb=22,
        recommended_model_mlx="mlx-community/Qwen3-14B-4bit",
        recommended_model_cuda="Qwen/Qwen2.5-14B-Instruct",
        recommended_model_ollama="qwen2.5:14b",
        lora_rank=8,
        lora_layers=12,
        lora_batch_size=1,
        lora_max_seq_len=1536,
        grad_checkpoint=True,
        notes="Runs 9B-14B models effortlessly with headroom for multi-app agents and fast LoRA.",
        max_kv_size=8192,
    ),
    HardwareTier(
        tier_id="studio-48gb",
        label="Studio / M-Pro Class (48-64 GB)",
        min_memory_gb=42,
        recommended_model_mlx="mlx-community/Qwen3-32B-4bit",
        recommended_model_cuda="Qwen/Qwen2.5-32B-Instruct",
        recommended_model_ollama="qwen2.5:32b",
        lora_rank=16,
        lora_layers=16,
        lora_batch_size=1,
        lora_max_seq_len=2048,
        grad_checkpoint=True,
        notes="Runs 8-bit 9B or 4-bit 32B models at 30+ tok/s with deep 16-layer nightly LoRA.",
        max_kv_size=16384,
    ),
    HardwareTier(
        tier_id="titan-96gb",
        label="Max / Ultra / Multi-GPU (96 GB+)",
        min_memory_gb=88,
        recommended_model_mlx="mlx-community/Qwen3-72B-4bit",
        recommended_model_cuda="Qwen/Qwen2.5-72B-Instruct",
        recommended_model_ollama="qwen2.5:72b",
        lora_rank=16,
        lora_layers=24,
        lora_batch_size=2,
        lora_max_seq_len=4096,
        grad_checkpoint=True,
        notes="Matches or exceeds dedicated $2k+ AI appliances using existing Studio/workstation silicon.",
        max_kv_size=32768,
    ),
]


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


CURATED_MODEL_CATALOG: list[dict[str, Any]] = [
    # 8 GB tier
    {
        "repo_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "name": "Qwen 2.5 0.5B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "compact-8gb",
        "min_ram_gb": 8,
        "est_size_gb": 0.35,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Ultra-fast compact model for instant LoRA experiments and constrained 8 GB Macs.",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "name": "Qwen 2.5 3B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "compact-8gb",
        "min_ram_gb": 8,
        "est_size_gb": 1.9,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Best everyday compact Apple Silicon model with snappy local LoRA dreaming.",
    },
    {
        "repo_id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "name": "Llama 3.2 3B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "compact-8gb",
        "min_ram_gb": 8,
        "est_size_gb": 1.85,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Compact Meta Llama 3.2 instruct model tuned for crisp conversational recall.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "name": "Qwen 2.5 3B Instruct (HF bf16)",
        "backend": "hf",
        "tier_id": "everyday-16gb",
        "min_ram_gb": 16,
        "est_size_gb": 6.2,
        "quantization": "bf16",
        "lora_supported": True,
        "notes": "Full-precision Hugging Face weights for NVIDIA CUDA QLoRA or Apple Silicon MLX.",
    },
    # 16 GB tier
    {
        "repo_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "name": "Qwen 2.5 7B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "everyday-16gb",
        "min_ram_gb": 16,
        "est_size_gb": 4.3,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Balanced 7B assistant for 16 GB Apple Silicon laptops with reliable tool use.",
    },
    {
        "repo_id": "mlx-community/Qwen3-8B-4bit",
        "name": "Qwen 3 8B (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "everyday-16gb",
        "min_ram_gb": 16,
        "est_size_gb": 4.6,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Modern 8B reasoning & general assistant that fits cleanly on 16 GB unified RAM.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "name": "Qwen 2.5 7B Instruct (HF bf16)",
        "backend": "hf",
        "tier_id": "pro-32gb",
        "min_ram_gb": 24,
        "est_size_gb": 15.2,
        "quantization": "bf16",
        "lora_supported": True,
        "notes": "Portable Hugging Face 7B base for NVIDIA 4-bit QLoRA (16 GB+ VRAM) or MLX.",
    },
    # 32 GB tier
    {
        "repo_id": "mlx-community/Qwen3-14B-4bit",
        "name": "Qwen 3 14B (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "pro-32gb",
        "min_ram_gb": 24,
        "est_size_gb": 8.4,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "High-accuracy 14B workhorse with comfortable headroom for 24-36 GB workstations.",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-14B-Instruct-4bit",
        "name": "Qwen 2.5 14B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "pro-32gb",
        "min_ram_gb": 24,
        "est_size_gb": 8.3,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Strong coding, synthesis, and multi-document recall for 24-36 GB Macs.",
    },
    # 48 GB tier
    {
        "repo_id": "mlx-community/Qwen3-32B-4bit",
        "name": "Qwen 3 32B (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "studio-48gb",
        "min_ram_gb": 48,
        "est_size_gb": 18.5,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Flagship 32B local intelligence tailored for 48-64 GB Apple Silicon Pro/Max/Studio.",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-32B-Instruct-4bit",
        "name": "Qwen 2.5 32B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "studio-48gb",
        "min_ram_gb": 48,
        "est_size_gb": 18.4,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Battle-tested 32B instruct model with deep 16-layer nightly LoRA support.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-14B-Instruct",
        "name": "Qwen 2.5 14B Instruct (HF bf16)",
        "backend": "hf",
        "tier_id": "studio-48gb",
        "min_ram_gb": 48,
        "est_size_gb": 29.5,
        "quantization": "bf16",
        "lora_supported": True,
        "notes": "Full-precision 14B Hugging Face model for 24-48 GB CUDA QLoRA setups.",
    },
    # 96 GB tier
    {
        "repo_id": "mlx-community/Llama-3.3-70B-Instruct-4bit",
        "name": "Llama 3.3 70B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "titan-96gb",
        "min_ram_gb": 96,
        "est_size_gb": 39.5,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Frontier-grade 70B local assistant for 96 GB+ Ultra/Max unified memory systems.",
    },
    {
        "repo_id": "mlx-community/Qwen2.5-72B-Instruct-4bit",
        "name": "Qwen 2.5 72B Instruct (MLX 4-bit)",
        "backend": "mlx",
        "tier_id": "titan-96gb",
        "min_ram_gb": 96,
        "est_size_gb": 41.0,
        "quantization": "4-bit",
        "lora_supported": True,
        "notes": "Maximum-capacity 72B local reasoning and continual LoRA on 96 GB+ workstations.",
    },
]


def _run_cmd(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def _detect_cpu_brand() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif sys_name == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _detect_nvidia() -> tuple[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    if not out:
        return None
    names: list[str] = []
    total_mb = 0.0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            names.append(parts[0])
            try:
                total_mb += float(parts[1])
            except ValueError:
                pass
    if not names:
        return None
    label = names[0] if len(names) == 1 else f"{len(names)}x {names[0]}"
    return label, round(total_mb / 1024.0, 1)


def _detect_power() -> tuple[bool, float | None]:
    if platform.system() == "Darwin":
        out = _run_cmd(["pmset", "-g", "batt"])
        if out:
            on_ac = "AC Power" in out
            pct: float | None = None
            for token in out.replace(";", " ").split():
                if token.endswith("%"):
                    try:
                        pct = float(token.rstrip("%"))
                        break
                    except ValueError:
                        pass
            return on_ac, pct
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            return bool(batt.power_plugged), round(float(batt.percent), 1)
    except Exception:
        pass
    # Desktop without battery sensor is on AC power
    return True, None


def _detect_idle_seconds() -> float | None:
    if platform.system() == "Darwin":
        out = _run_cmd(["ioreg", "-c", "IOHIDSystem"])
        for line in out.splitlines():
            if "HIDIdleTime" in line and "=" in line:
                try:
                    raw = line.split("=")[-1].strip()
                    return round(int(raw) / 1_000_000_000.0, 1)
                except ValueError:
                    pass
    return None


def _detect_lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        finally:
            s.close()
    except Exception:
        pass
    # Fallback to psutil interfaces
    try:
        for iface, addrs in psutil.net_if_addrs().items():
            if iface.startswith(("lo", "utun", "awdl", "llw")):
                continue
            for addr in addrs:
                if addr.family == socket.AF_INET and not addr.address.startswith(("127.", "169.254.")):
                    return addr.address
    except Exception:
        pass
    return None


def _detect_tailscale_ip() -> str | None:
    if shutil.which("tailscale"):
        out = _run_cmd(["tailscale", "ip", "-4"])
        if out:
            return out.splitlines()[0].strip()
    try:
        for _, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address.startswith("100."):
                    # CGNAT 100.64.0.0/10 used by Tailscale
                    second = int(addr.address.split(".")[1])
                    if 64 <= second <= 127:
                        return addr.address
    except Exception:
        pass
    return None


def _has_python_module(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def select_hardware_tier(effective_memory_gb: float) -> HardwareTier:
    chosen = HARDWARE_TIERS[0]
    for tier in HARDWARE_TIERS:
        if effective_memory_gb >= tier.min_memory_gb:
            chosen = tier
    return chosen


def profile_hardware() -> HardwareProfile:
    sys_name = platform.system()
    arch = platform.machine()
    cpu_brand = _detect_cpu_brand()
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 1)
    avail_ram_gb = round(vm.available / (1024**3), 1)
    disk = shutil.disk_usage(Path.home())
    disk_free_gb = round(disk.free / (1024**3), 1)

    has_mlx = _has_python_module("mlx") and _has_python_module("mlx_lm")
    has_torch = _has_python_module("torch")
    has_peft = _has_python_module("peft")
    has_ollama = bool(shutil.which("ollama"))
    has_llama_cpp = bool(shutil.which("llama-server") or shutil.which("llama-cli"))

    accelerator = "cpu"
    accelerator_name = cpu_brand
    unified_memory = False
    vram_gb = 0.0
    effective_ai_memory_gb = round(total_ram_gb * 0.65, 1)

    if sys_name == "Darwin" and arch == "arm64":
        accelerator = "apple-metal"
        accelerator_name = f"{cpu_brand} (Apple Metal Unified GPU)"
        unified_memory = True
        # macOS allows ~75% of unified memory to be wired by Metal
        vram_gb = round(total_ram_gb * 0.75, 1)
        effective_ai_memory_gb = total_ram_gb
    else:
        nv = _detect_nvidia()
        if nv is not None:
            accelerator = "nvidia-cuda"
            accelerator_name = nv[0]
            vram_gb = nv[1]
            effective_ai_memory_gb = vram_gb

    if accelerator == "apple-metal" and has_mlx:
        preferred_backend = "mlx"
        dream_backend = "mlx-lora"
    elif accelerator == "nvidia-cuda" and has_torch and has_peft:
        preferred_backend = "cuda-peft"
        dream_backend = "cuda-qlora"
    else:
        preferred_backend = "openai-compat"
        dream_backend = "mlx-lora" if has_mlx else ("cuda-qlora" if (has_torch and has_peft) else "distill-only")

    on_ac, batt_pct = _detect_power()
    idle_secs = _detect_idle_seconds()
    tier = select_hardware_tier(effective_ai_memory_gb)

    return HardwareProfile(
        hostname=socket.gethostname(),
        os_name=sys_name,
        os_version=platform.release(),
        arch=arch,
        cpu_brand=cpu_brand,
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        accelerator=accelerator,
        accelerator_name=accelerator_name,
        unified_memory=unified_memory,
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        vram_gb=vram_gb,
        effective_ai_memory_gb=effective_ai_memory_gb,
        disk_free_gb=disk_free_gb,
        on_ac_power=on_ac,
        battery_percent=batt_pct,
        cpu_percent=round(psutil.cpu_percent(interval=None), 1),
        memory_percent=round(vm.percent, 1),
        idle_seconds=idle_secs,
        lan_ip=_detect_lan_ip(),
        tailscale_ip=_detect_tailscale_ip(),
        preferred_backend=preferred_backend,
        dream_backend=dream_backend,
        capabilities={
            "mlx": has_mlx,
            "torch": has_torch,
            "peft": has_peft,
            "ollama": has_ollama,
            "llama_cpp": has_llama_cpp,
        },
        tier=asdict(tier),
    )


def _dir_size_gb(path: Path) -> float:
    total = 0
    seen_inodes: set[int] = set()
    try:
        for p in path.rglob("*"):
            try:
                st = p.stat()  # follows symlinks into HF blobs
                if p.is_file() and st.st_ino not in seen_inodes:
                    seen_inodes.add(st.st_ino)
                    total += st.st_size
            except OSError:
                continue
    except OSError:
        pass
    return round(total / (1024**3), 2)


def _inspect_model_dir(model_dir: Path, source: str, display_name: str | None = None) -> DiscoveredModel | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    has_weights = any(model_dir.glob("*.safetensors")) or (model_dir / "weights.npz").is_file()
    if not has_weights:
        return None
    try:
        cfg = json.loads(cfg_path.read_text(errors="ignore"))
    except Exception:
        return None

    archs = cfg.get("architectures") or []
    arch = str(archs[0]) if archs else str(cfg.get("model_type", "unknown"))
    # Only include causal LMs (skip Whisper/ASR/embedding-only models)
    model_type = str(cfg.get("model_type", "")).lower()
    if any(skip in model_type for skip in ("whisper", "wav2vec", "clip", "bert", "roberta")):
        return None
    if archs and not any("LM" in str(a) or "Causal" in str(a) for a in archs):
        return None

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if isinstance(qcfg, dict) and qcfg.get("bits"):
        quant = f"{qcfg['bits']}-bit"
        backend = "mlx"
    else:
        quant = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bf16")
        backend = "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "hf"

    size_gb = _dir_size_gb(model_dir)
    name = display_name or model_dir.name
    return DiscoveredModel(
        id=str(model_dir.resolve()),
        name=name,
        path=str(model_dir.resolve()),
        backend=backend,
        size_gb=size_gb,
        quantization=quant,
        architecture=arch,
        lora_supported=True,
        source=source,
    )


def discover_local_models(extra_dirs: list[Path] | None = None) -> list[DiscoveredModel]:
    """Scan local disk caches (HF hub, Morel models, MLX caches, Ollama) for zero-download readiness."""
    found: list[DiscoveredModel] = []
    seen_paths: set[str] = set()

    def _add(m: DiscoveredModel | None) -> None:
        if m and m.path not in seen_paths:
            seen_paths.add(m.path)
            found.append(m)

    # 1. Morel managed models dir (~/.morel/models)
    morel_models = Path.home() / ".morel" / "models"
    if morel_models.is_dir():
        for sub in sorted(morel_models.iterdir()):
            if sub.is_dir():
                _add(_inspect_model_dir(sub, source="morel-models", display_name=sub.name))

    # 2. HuggingFace Hub cache (~/.cache/huggingface/hub)
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if hf_hub.is_dir():
        for repo_dir in sorted(hf_hub.glob("models--*")):
            snapshots = repo_dir / "snapshots"
            if not snapshots.is_dir():
                continue
            snaps = sorted([p for p in snapshots.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
            if not snaps:
                continue
            pretty = repo_dir.name.replace("models--", "").replace("--", "/")
            _add(_inspect_model_dir(snaps[0], source="hf-cache", display_name=pretty))

    # 3. Any local MLX model directories under ~/.cache (e.g., ~/.cache/cadence-9b/mlx-8bit)
    cache_root = Path.home() / ".cache"
    if cache_root.is_dir():
        for cfg in cache_root.glob("*/*/config.json"):
            if "huggingface" in cfg.parts:
                continue
            parent = cfg.parent
            label = f"{parent.parent.name}/{parent.name}"
            _add(_inspect_model_dir(parent, source="local-cache", display_name=label))
        for cfg in cache_root.glob("*/config.json"):
            if "huggingface" in cfg.parts:
                continue
            parent = cfg.parent
            _add(_inspect_model_dir(parent, source="local-cache", display_name=parent.name))

    # 4. Extra user-specified directories
    for d in extra_dirs or []:
        if d.is_dir():
            _add(_inspect_model_dir(d, source="custom", display_name=d.name))

    # 5. Local Ollama models (if Ollama daemon is already running locally)
    try:
        import httpx

        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=0.4)
        if resp.status_code == 200:
            for item in resp.json().get("models", []):
                mname = item.get("name", "")
                if not mname:
                    continue
                size_gb = round(float(item.get("size", 0)) / (1024**3), 2)
                key = f"ollama://{mname}"
                if key not in seen_paths:
                    seen_paths.add(key)
                    found.append(
                        DiscoveredModel(
                            id=key,
                            name=f"ollama/{mname}",
                            path=key,
                            backend="ollama",
                            size_gb=size_gb,
                            quantization=str(item.get("details", {}).get("quantization_level", "gguf")),
                            architecture=str(item.get("details", {}).get("family", "gguf")),
                            lora_supported=False,
                            source="ollama",
                        )
                    )
    except Exception:
        pass

    # Prefer general-purpose LoRA-capable models that fit comfortably in memory,
    # selecting the strongest capacity model that stays within ~40% of effective AI memory.
    vm_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    safe_budget_gb = max(4.0, vm_gb * 0.40)

    def _sort_key(m: DiscoveredModel) -> tuple[int, int, int, float]:
        lora_ok = 0 if m.lora_supported else 1
        fits = 0 if m.size_gb <= safe_budget_gb else 1
        is_general_instruct = 0 if any(k in m.name.lower() for k in ("instruct", "chat", "qwen3", "llama-3")) else 1
        # Larger size within safe budget is generally more capable
        return (lora_ok, fits, is_general_instruct, -m.size_gb)

    found.sort(key=_sort_key)
    return found


def recommended_max_kv_size(hw: HardwareProfile | None = None) -> int:
    """Return a safe KV cache ceiling (tokens) derived from hardware memory tier."""
    profile = hw or profile_hardware()
    tier = profile.tier or asdict(select_hardware_tier(profile.effective_ai_memory_gb))
    val = tier.get("max_kv_size")
    if isinstance(val, int) and val >= 512:
        return val
    eff = float(profile.effective_ai_memory_gb or 8.0)
    if eff < 14:
        return 2048
    if eff < 22:
        return 4096
    if eff < 42:
        return 8192
    if eff < 88:
        return 16384
    return 32768


def _cached_hf_repo_ids() -> set[str]:
    """Return set of Hugging Face repo IDs that have a complete snapshot on local disk."""
    cached: set[str] = set()
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not hf_hub.is_dir():
        return cached
    for repo_dir in hf_hub.glob("models--*"):
        snapshots = repo_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        for snap in snapshots.iterdir():
            if snap.is_dir() and (snap / "config.json").is_file() and (
                any(snap.glob("*.safetensors")) or (snap / "weights.npz").is_file()
            ):
                repo_id = repo_dir.name.replace("models--", "", 1).replace("--", "/")
                cached.add(repo_id)
                break
    return cached


def get_recommended_models_catalog(hw: HardwareProfile | None = None) -> list[dict[str, Any]]:
    """Return curated real open-weights MLX & HF models annotated for this machine's RAM tier and cache state."""
    profile = hw or profile_hardware()
    eff_gb = float(profile.effective_ai_memory_gb or 8.0)
    disk_gb = float(profile.disk_free_gb or 0.0)
    tier_id = str((profile.tier or {}).get("tier_id", ""))
    is_apple = profile.accelerator == "apple-metal"
    cached_repos = _cached_hf_repo_ids()

    # Keep comfortable room for KV cache, OS, and LoRA activations (~62% of effective AI memory)
    mem_ceiling_gb = max(2.5, eff_gb * 0.62)

    catalog: list[dict[str, Any]] = []
    for entry in CURATED_MODEL_CATALOG:
        est = float(entry["est_size_gb"])
        min_ram = float(entry["min_ram_gb"])
        backend = str(entry["backend"])

        # Compatibility + memory headroom check
        mem_ok = est <= mem_ceiling_gb and eff_gb >= (min_ram * 0.82)
        disk_ok = disk_gb <= 0 or disk_gb >= (est + 1.0)
        backend_ok = True
        if backend == "mlx" and not is_apple and not profile.capabilities.get("mlx"):
            backend_ok = False
        fits = bool(mem_ok and disk_ok and backend_ok)

        recommended_match = (
            entry["repo_id"] == (profile.tier or {}).get("recommended_model_mlx")
            if is_apple
            else entry["repo_id"] == (profile.tier or {}).get("recommended_model_cuda")
        ) or (entry["tier_id"] == tier_id and ((is_apple and backend == "mlx") or (not is_apple and backend == "hf")))

        catalog.append(
            {
                "repo_id": entry["repo_id"],
                "name": entry["name"],
                "backend": backend,
                "tier_id": entry["tier_id"],
                "min_ram_gb": entry["min_ram_gb"],
                "est_size_gb": est,
                "quantization": entry["quantization"],
                "lora_supported": bool(entry["lora_supported"]),
                "fits_this_machine": fits,
                "installed": entry["repo_id"] in cached_repos,
                "recommended": bool(recommended_match and fits),
                "notes": entry["notes"],
            }
        )

    # Prioritize native backend + fits + recommended + installed while preserving clean RAM-tier order
    def _order(item: dict[str, Any]) -> tuple[int, int, int, float]:
        native = 0 if ((is_apple and item["backend"] == "mlx") or (not is_apple and item["backend"] == "hf")) else 1
        fits_rank = 0 if item["fits_this_machine"] else 1
        rec_rank = 0 if item["recommended"] else 1
        return (native, fits_rank, rec_rank, float(item["est_size_gb"]))

    catalog.sort(key=_order)
    return catalog


def pull_hf_model(
    repo_id: str,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    *,
    air_gapped: bool = False,
) -> str:
    """Download an open-weights model snapshot from Hugging Face into the standard HF cache with real progress callbacks.

    Raises PermissionError immediately if `air_gapped=True` (callers must enforce air-gap policy and audit).
    """
    clean_repo = (repo_id or "").strip()
    if not clean_repo or not _HF_REPO_ID_RE.match(clean_repo):
        raise ValueError(
            f"Invalid Hugging Face repository ID `{repo_id}`. Expected format `org/model-name`."
        )

    if air_gapped:
        raise PermissionError(
            f"Air-Gap Mode is active: blocked outbound Hugging Face model download for `{clean_repo}`."
        )

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm as hf_tqdm

    def _emit(payload: dict[str, Any]) -> None:
        if on_progress is None:
            return
        try:
            on_progress(payload)
        except Exception:
            pass

    _emit(
        {
            "stage": "starting",
            "repo_id": clean_repo,
            "percent": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "file": "",
            "message": f"Resolving Hugging Face snapshot for {clean_repo}...",
        }
    )

    last_emit = [0.0]

    class _MorelProgressTqdm(hf_tqdm):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._morel_desc = str(kwargs.get("desc") or "")
            self._morel_total = int(kwargs.get("total") or 0)
            self._morel_done = int(kwargs.get("initial") or 0)
            kwargs["disable"] = True  # Never leak ANSI progress bars into daemon stdout/stderr
            super().__init__(*args, **kwargs)

        def update(self, n: int | float = 1) -> bool | None:
            self._morel_done += int(n or 0)
            now = time.monotonic()
            total = int(getattr(self, "total", None) or self._morel_total or 0)
            pct = round(min(100.0, (self._morel_done / total) * 100.0), 1) if total > 0 else 0.0
            if (now - last_emit[0]) >= 0.2 or (total > 0 and self._morel_done >= total):
                last_emit[0] = now
                _emit(
                    {
                        "stage": "downloading",
                        "repo_id": clean_repo,
                        "percent": pct,
                        "downloaded_bytes": self._morel_done,
                        "total_bytes": total,
                        "file": self._morel_desc,
                        "message": f"{self._morel_desc or clean_repo} ({pct:.1f}%)",
                    }
                )
            return super().update(n)

        def close(self) -> None:
            total = int(getattr(self, "total", None) or self._morel_total or 0)
            if total > 0:
                _emit(
                    {
                        "stage": "downloading",
                        "repo_id": clean_repo,
                        "percent": 100.0,
                        "downloaded_bytes": total,
                        "total_bytes": total,
                        "file": self._morel_desc,
                        "message": f"Finished {self._morel_desc or clean_repo}",
                    }
                )
            super().close()

    snapshot_path = snapshot_download(
        repo_id=clean_repo,
        tqdm_class=_MorelProgressTqdm if on_progress is not None else None,
    )
    resolved = str(Path(snapshot_path).resolve())
    _emit(
        {
            "stage": "completed",
            "repo_id": clean_repo,
            "percent": 100.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "file": "",
            "path": resolved,
            "message": f"Downloaded {clean_repo} to {resolved}",
        }
    )
    return resolved


CLUSTER_MODEL_CLASSES: list[tuple[float, str, str]] = [
    (120.0, "180B+", "mlx-community/Qwen3-235B-A22B-4bit"),
    (88.0, "120B", "mlx-community/Mistral-Large-Instruct-2411-4bit"),
    (56.0, "70B", "mlx-community/Llama-3.3-70B-Instruct-4bit"),
    (28.0, "32B", "mlx-community/Qwen3-32B-4bit"),
    (14.0, "14B", "mlx-community/Qwen3-14B-4bit"),
    (0.0, "8B", "mlx-community/Qwen3-8B-4bit"),
]


def _extract_node_field(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def estimate_cluster_capacity(nodes: list[Any] | None = None) -> dict[str, Any]:
    """Calculate real pooled unified/VRAM capacity and the largest frontier model class unlocked across devices."""
    items = list(nodes or [])
    if not items:
        hw = profile_hardware()
        items = [
            {
                "node_id": f"local-{hw.hostname}",
                "hostname": hw.hostname,
                "accelerator": hw.accelerator,
                "total_ram_gb": hw.total_ram_gb,
                "available_ram_gb": hw.available_ram_gb,
                "effective_memory_gb": hw.effective_ai_memory_gb,
                "is_local": True,
                "status": "online",
            }
        ]

    healthy_statuses = {"online", "loaded", "healthy", "ready"}
    online_items: list[Any] = []
    local_eff_gb: float | None = None

    for n in items:
        status = str(_extract_node_field(n, "status", "online") or "online").lower()
        is_local = bool(_extract_node_field(n, "is_local", False))
        eff = _extract_node_field(n, "effective_memory_gb", None)
        if eff is None:
            eff = _extract_node_field(n, "effective_ai_memory_gb", 0.0)
        eff_val = max(0.0, float(eff or 0.0))
        if is_local and local_eff_gb is None and eff_val > 0:
            local_eff_gb = eff_val
        if status in healthy_statuses or (is_local and status not in {"offline", "error"}):
            online_items.append(n)

    if not online_items and items:
        # Fall back to local node if present, otherwise first node
        online_items = [next((n for n in items if _extract_node_field(n, "is_local", False)), items[0])]

    total_ram_gb = 0.0
    available_ram_gb = 0.0
    pooled_memory_gb = 0.0
    parsed_online: list[dict[str, Any]] = []

    for idx, n in enumerate(online_items):
        tot = max(0.0, float(_extract_node_field(n, "total_ram_gb", 0.0) or 0.0))
        avail = max(0.0, float(_extract_node_field(n, "available_ram_gb", 0.0) or 0.0))
        eff = _extract_node_field(n, "effective_memory_gb", None)
        if eff is None:
            eff = _extract_node_field(n, "effective_ai_memory_gb", tot)
        eff_val = max(0.0, float(eff or tot))
        total_ram_gb += tot
        available_ram_gb += avail
        pooled_memory_gb += eff_val
        parsed_online.append(
            {
                "node_id": str(_extract_node_field(n, "node_id", f"node-{idx}")),
                "hostname": str(_extract_node_field(n, "hostname", f"node-{idx}")),
                "accelerator": str(_extract_node_field(n, "accelerator", "unknown")),
                "total_ram_gb": round(tot, 2),
                "available_ram_gb": round(avail, 2),
                "effective_memory_gb": round(eff_val, 2),
                "is_local": bool(_extract_node_field(n, "is_local", False)),
                "status": str(_extract_node_field(n, "status", "online")),
            }
        )

    total_ram_gb = round(total_ram_gb, 2)
    available_ram_gb = round(available_ram_gb, 2)
    pooled_memory_gb = round(pooled_memory_gb, 2)

    if local_eff_gb is None:
        local_eff_gb = parsed_online[0]["effective_memory_gb"] if parsed_online else max(1.0, pooled_memory_gb)

    for entry in parsed_online:
        entry["share_pct"] = (
            round(100.0 * entry["effective_memory_gb"] / pooled_memory_gb, 1)
            if pooled_memory_gb > 0
            else round(100.0 / max(1, len(parsed_online)), 1)
        )

    unlocked_class = "8B"
    recommended_model = "mlx-community/Qwen3-8B-4bit"
    for min_gb, model_class, repo_id in CLUSTER_MODEL_CLASSES:
        if pooled_memory_gb >= min_gb:
            unlocked_class = model_class
            recommended_model = repo_id
            break

    # ~72% usable wired memory across nodes, ~0.56 GB per 1B 4-bit parameters + KV headroom
    max_params_4bit_b = round((pooled_memory_gb * 0.72) / 0.56, 1) if pooled_memory_gb > 0 else 0.0

    return {
        "node_count": len(items),
        "online_node_count": len(online_items),
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": available_ram_gb,
        "pooled_memory_gb": pooled_memory_gb,
        "single_node_memory_gb": round(float(local_eff_gb), 2),
        "memory_multiplier": round(pooled_memory_gb / max(0.5, float(local_eff_gb)), 2),
        "unlocked_model_class": unlocked_class,
        "recommended_cluster_model": recommended_model,
        "max_parameters_4bit_b": max_params_4bit_b,
        "beats_appliance_128gb": bool(pooled_memory_gb >= 128.0),
        "node_contributions": parsed_online,
    }

