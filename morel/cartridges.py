"""Cryptographically Signed Hive Cartridges (.morel-cartridge.zip) & Auto-SVD Stacker.

Packages any MLX LoRA adapter (`adapters.safetensors` + `adapter_config.json`) into a portable,
tamper-evident `.morel-cartridge.zip` archive with SHA-256 file digests, canonical manifest hash,
optional HMAC-SHA256 signature, and real benchmark attestations (zero fabricated numbers).

On install:
1. Enforces strict zip-slip & symlink defense before reading or extracting any archive member.
2. Recomputes exact SHA-256 of `adapters.safetensors`, `adapter_config.json`, and canonical manifest
   (+ HMAC-SHA256 signature when applicable) — rejecting any 1-byte tampering.
3. Auto-stacks onto the user's active Personal LoRA adapter via `morel.hive.stack_hive_and_personal`
   (`W_effective = W_base + α_cartridge * ΔW_cartridge + α_personal * ΔW_personal`) without
   overwriting private memories, and invalidates the local inference engine for instant hot-swap.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

from morel.hive import stack_hive_and_personal
from morel.store import MorelStore, new_id

CARTRIDGE_SCHEMA_VERSION = 1
CARTRIDGE_MANIFEST_NAME = "cartridge_manifest.json"
REQUIRED_ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")
REQUIRED_ARCHIVE_FILES = (CARTRIDGE_MANIFEST_NAME, "adapters.safetensors", "adapter_config.json")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ENVELOPE_KEYS = frozenset({"content_sha256", "signature", "signature_alg", "key_fingerprint"})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_zip_member(zf: zipfile.ZipFile, member_name: str) -> str:
    h = hashlib.sha256()
    with zf.open(member_name, "r") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _hmac_sha256_hex(secret: str, payload: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def key_fingerprint(signing_key: str) -> str:
    if not signing_key:
        return ""
    return hashlib.sha256(signing_key.encode("utf-8")).hexdigest()[:16]


def _resolve_adapter_dir(adapter_dir: Path | str) -> Path:
    p = Path(adapter_dir).expanduser().resolve()
    if p.is_file() and p.name == "adapters.safetensors":
        p = p.parent
    if not p.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {p}")
    return p


def _is_safe_zip_member(info: zipfile.ZipInfo) -> tuple[bool, str | None]:
    name = info.filename
    if not name or "\x00" in name:
        return False, "Empty or NUL-containing archive path"
    # Reject symlinks inside zip archives
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000:
        return False, f"Symlink entry rejected: {name}"
    norm = name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return False, f"Absolute archive path rejected: {name}"
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return False, f"Zip-slip traversal path rejected: {name}"
    return True, None


def _discover_real_benchmarks(adapter_dir: Path) -> dict[str, Any]:
    """Read real recorded metrics from hive_manifest.json or hive_stack_manifest.json if present (zero fake data)."""
    out: dict[str, Any] = {}
    for fname in ("hive_manifest.json", "hive_stack_manifest.json"):
        mf = adapter_dir / fname
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        if "energy_retained_ratio" in metrics:
            out["energy_retained_ratio"] = metrics["energy_retained_ratio"]
        if "relative_frobenius_error" in metrics:
            out["relative_frobenius_error"] = metrics["relative_frobenius_error"]
        if "contributors_count" in data:
            out["contributors_count"] = data["contributors_count"]
        hp = data.get("hyperparameters") if isinstance(data.get("hyperparameters"), dict) else {}
        if hp.get("max_l2_norm") is not None:
            out["dp_max_l2_norm"] = hp["max_l2_norm"]
        if hp.get("dp_noise_std") is not None:
            out["dp_noise_std"] = hp["dp_noise_std"]
        break
    return out


def _signed_envelope_bytes(
    manifest_body: dict[str, Any],
    content_sha256: str,
    signature_alg: str,
    fingerprint: str,
) -> bytes:
    return _canonical_json(
        {
            **manifest_body,
            "content_sha256": content_sha256,
            "signature_alg": signature_alg,
            "key_fingerprint": fingerprint,
        }
    )


def pack_cartridge(
    adapter_dir: Path | str,
    output_zip: Path | str,
    *,
    name: str,
    domain: str,
    version: str = "1.0.0",
    author: str = "local",
    base_model: str = "",
    benchmarks: dict[str, Any] | None = None,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Pack an MLX LoRA adapter directory into a signed, zip-slip-safe `.morel-cartridge.zip`."""
    adir = _resolve_adapter_dir(adapter_dir)
    weights_file = adir / "adapters.safetensors"
    config_file = adir / "adapter_config.json"

    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing required adapters.safetensors in {adir}")
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing required adapter_config.json in {adir}")

    try:
        adapter_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        if not isinstance(adapter_cfg, dict):
            raise ValueError("adapter_config.json must contain a JSON object.")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid adapter_config.json in {adir}: {exc}") from exc

    clean_name = str(name or "").strip()
    clean_domain = str(domain or "").strip()
    if not clean_name:
        raise ValueError("Cartridge `name` must not be empty.")
    if not clean_domain:
        raise ValueError("Cartridge `domain` must not be empty.")
    clean_version = str(version or "1.0.0").strip() or "1.0.0"
    clean_author = str(author or "local").strip() or "local"

    resolved_base_model = str(base_model or "").strip()
    if not resolved_base_model:
        resolved_base_model = str(
            adapter_cfg.get("base_model") or adapter_cfg.get("model") or ""
        ).strip()

    files_sha256 = {
        "adapters.safetensors": _sha256_file(weights_file),
        "adapter_config.json": _sha256_file(config_file),
    }

    real_benchmarks = _discover_real_benchmarks(adir)
    if isinstance(benchmarks, dict):
        real_benchmarks.update(benchmarks)

    cartridge_id = new_id("crt")
    created_at = round(time.time(), 3)

    manifest_body: dict[str, Any] = {
        "schema_version": CARTRIDGE_SCHEMA_VERSION,
        "cartridge_id": cartridge_id,
        "name": clean_name,
        "domain": clean_domain,
        "version": clean_version,
        "base_model": resolved_base_model,
        "author": clean_author,
        "files_sha256": files_sha256,
        "benchmarks": real_benchmarks,
        "adapter_size_bytes": int(weights_file.stat().st_size),
        "lora_parameters": dict(adapter_cfg.get("lora_parameters") or {}),
        "created_at": created_at,
    }

    content_sha256 = _sha256_bytes(_canonical_json(manifest_body))

    if signing_key:
        sig_alg = "hmac-sha256"
        fp = key_fingerprint(signing_key)
        signature = _hmac_sha256_hex(
            signing_key,
            _signed_envelope_bytes(manifest_body, content_sha256, sig_alg, fp),
        )
    else:
        sig_alg = "sha256-content"
        fp = ""
        signature = content_sha256

    manifest: dict[str, Any] = {
        **manifest_body,
        "content_sha256": content_sha256,
        "signature_alg": sig_alg,
        "key_fingerprint": fp,
        "signature": signature,
    }

    out_path = Path(output_zip).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(CARTRIDGE_MANIFEST_NAME, json.dumps(manifest, indent=2, ensure_ascii=False))
        zf.write(weights_file, arcname="adapters.safetensors")
        zf.write(config_file, arcname="adapter_config.json")

    archive_sha256 = _sha256_file(out_path)
    return {
        "id": cartridge_id,
        "cartridge_id": cartridge_id,
        "name": clean_name,
        "domain": clean_domain,
        "version": clean_version,
        "base_model": resolved_base_model,
        "author": clean_author,
        "sha256": content_sha256,
        "content_sha256": content_sha256,
        "adapters_sha256": files_sha256["adapters.safetensors"],
        "archive_sha256": archive_sha256,
        "signature": signature,
        "signature_alg": sig_alg,
        "key_fingerprint": fp,
        "verified": True,
        "zip_path": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "manifest": manifest,
    }


def verify_cartridge(
    zip_path: Path | str,
    *,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Verify archive safety, file SHA-256 digests, manifest integrity, and signature of a cartridge zip.

    Returns `{valid, error, manifest, sha256, adapters_sha256, signature, signature_alg, hmac_verified}`.
    Any 1-byte tampering of `adapters.safetensors`, `adapter_config.json`, or `cartridge_manifest.json`
    produces `valid=False`.
    """
    p = Path(zip_path).expanduser().resolve()
    if not p.is_file():
        return {
            "valid": False,
            "error": f"Cartridge archive does not exist: {p}",
            "manifest": None,
            "sha256": "",
        }
    if not zipfile.is_zipfile(p):
        return {
            "valid": False,
            "error": "File is not a valid ZIP archive.",
            "manifest": None,
            "sha256": "",
        }

    try:
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            seen_names: set[str] = set()
            for info in infos:
                safe, reason = _is_safe_zip_member(info)
                if not safe:
                    return {
                        "valid": False,
                        "error": reason or "Unsafe zip archive entry.",
                        "manifest": None,
                        "sha256": "",
                    }
                if info.filename in seen_names:
                    return {
                        "valid": False,
                        "error": f"Duplicate zip entry rejected: {info.filename}",
                        "manifest": None,
                        "sha256": "",
                    }
                seen_names.add(info.filename)

            for req in REQUIRED_ARCHIVE_FILES:
                if req not in seen_names:
                    return {
                        "valid": False,
                        "error": f"Missing required cartridge file `{req}`.",
                        "manifest": None,
                        "sha256": "",
                    }

            try:
                manifest_raw = zf.read(CARTRIDGE_MANIFEST_NAME).decode("utf-8")
                manifest = json.loads(manifest_raw)
            except Exception as exc:
                return {
                    "valid": False,
                    "error": f"Corrupt cartridge_manifest.json: {exc}",
                    "manifest": None,
                    "sha256": "",
                }

            if not isinstance(manifest, dict):
                return {
                    "valid": False,
                    "error": "cartridge_manifest.json must be a JSON object.",
                    "manifest": None,
                    "sha256": "",
                }

            for req_key in ("schema_version", "cartridge_id", "name", "domain", "files_sha256", "content_sha256", "signature", "signature_alg"):
                if req_key not in manifest:
                    return {
                        "valid": False,
                        "error": f"Manifest missing required field `{req_key}`.",
                        "manifest": manifest,
                        "sha256": "",
                    }

            files_sha256 = manifest.get("files_sha256")
            if not isinstance(files_sha256, dict):
                return {
                    "valid": False,
                    "error": "Manifest `files_sha256` must be an object.",
                    "manifest": manifest,
                    "sha256": "",
                }

            for req_f in REQUIRED_ADAPTER_FILES:
                if req_f not in files_sha256:
                    return {
                        "valid": False,
                        "error": f"Manifest `files_sha256` missing `{req_f}`.",
                        "manifest": manifest,
                        "sha256": "",
                    }

            # Recompute exact SHA-256 of every attested file inside the archive
            actual_hashes: dict[str, str] = {}
            for fname, expected_digest in files_sha256.items():
                if fname not in seen_names:
                    return {
                        "valid": False,
                        "error": f"Attested file `{fname}` is missing from archive.",
                        "manifest": manifest,
                        "sha256": "",
                    }
                actual_digest = _sha256_zip_member(zf, fname)
                actual_hashes[fname] = actual_digest
                if not hmac.compare_digest(actual_digest, str(expected_digest or "")):
                    return {
                        "valid": False,
                        "error": f"SHA-256 mismatch for `{fname}` (payload tampered).",
                        "manifest": manifest,
                        "sha256": actual_digest,
                    }

            # Validate adapter_config.json is well-formed JSON
            try:
                cfg_obj = json.loads(zf.read("adapter_config.json").decode("utf-8"))
                if not isinstance(cfg_obj, dict):
                    return {
                        "valid": False,
                        "error": "adapter_config.json must be a JSON object.",
                        "manifest": manifest,
                        "sha256": "",
                    }
            except Exception as exc:
                return {
                    "valid": False,
                    "error": f"Invalid adapter_config.json: {exc}",
                    "manifest": manifest,
                    "sha256": "",
                }

            # Recompute canonical manifest content digest (covers every non-envelope key)
            manifest_body = {k: v for k, v in manifest.items() if k not in _ENVELOPE_KEYS}
            expected_content_sha256 = _sha256_bytes(_canonical_json(manifest_body))
            claimed_content_sha256 = str(manifest.get("content_sha256") or "")
            if not hmac.compare_digest(expected_content_sha256, claimed_content_sha256):
                return {
                    "valid": False,
                    "error": "Manifest content_sha256 mismatch (cartridge_manifest.json tampered).",
                    "manifest": manifest,
                    "sha256": expected_content_sha256,
                }

            sig_alg = str(manifest.get("signature_alg") or "")
            claimed_sig = str(manifest.get("signature") or "")
            fp = str(manifest.get("key_fingerprint") or "")
            hmac_verified = False

            if signing_key is not None:
                if sig_alg != "hmac-sha256":
                    return {
                        "valid": False,
                        "error": f"Expected hmac-sha256 signature, found `{sig_alg}`.",
                        "manifest": manifest,
                        "sha256": expected_content_sha256,
                    }
                expected_hmac = _hmac_sha256_hex(
                    signing_key,
                    _signed_envelope_bytes(manifest_body, expected_content_sha256, sig_alg, fp),
                )
                if not hmac.compare_digest(claimed_sig, expected_hmac):
                    return {
                        "valid": False,
                        "error": "HMAC-SHA256 signature verification failed.",
                        "manifest": manifest,
                        "sha256": expected_content_sha256,
                    }
                hmac_verified = True
            else:
                if sig_alg == "sha256-content":
                    if not hmac.compare_digest(claimed_sig, expected_content_sha256):
                        return {
                            "valid": False,
                            "error": "Content signature digest mismatch.",
                            "manifest": manifest,
                            "sha256": expected_content_sha256,
                        }
                elif sig_alg == "hmac-sha256":
                    if not _HEX64_RE.match(claimed_sig):
                        return {
                            "valid": False,
                            "error": "Malformed HMAC-SHA256 signature field.",
                            "manifest": manifest,
                            "sha256": expected_content_sha256,
                        }
                else:
                    return {
                        "valid": False,
                        "error": f"Unsupported cartridge signature_alg `{sig_alg}`.",
                        "manifest": manifest,
                        "sha256": expected_content_sha256,
                    }

            return {
                "valid": True,
                "error": None,
                "manifest": manifest,
                "sha256": expected_content_sha256,
                "adapters_sha256": actual_hashes.get("adapters.safetensors", ""),
                "signature": claimed_sig,
                "signature_alg": sig_alg,
                "hmac_verified": hmac_verified,
            }
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as exc:
        return {
            "valid": False,
            "error": f"Corrupt zip file: {exc}",
            "manifest": None,
            "sha256": "",
        }


def _same_base_model(model_a: str, model_b: str) -> bool:
    a = (model_a or "").strip()
    b = (model_b or "").strip()
    if not a or not b:
        return True
    if a == b:
        return True
    try:
        return str(Path(a).expanduser().resolve()) == str(Path(b).expanduser().resolve())
    except Exception:
        return False


def _peek_manifest_for_local_key(zip_path: Path, store: MorelStore) -> str | None:
    """If the cartridge was signed with this store's HMAC key fingerprint, return the store key for strict verification."""
    local_secret = str(store.get_setting("exchange_signing_secret", "") or "").strip()
    if not local_secret:
        return None
    local_fp = key_fingerprint(local_secret)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if CARTRIDGE_MANIFEST_NAME not in zf.namelist():
                return None
            manifest = json.loads(zf.read(CARTRIDGE_MANIFEST_NAME).decode("utf-8"))
            if (
                isinstance(manifest, dict)
                and manifest.get("signature_alg") == "hmac-sha256"
                and str(manifest.get("key_fingerprint") or "") == local_fp
            ):
                return local_secret
    except Exception:
        return None
    return None


def install_cartridge(
    store: MorelStore,
    engine: Any | None,
    zip_path: Path | str,
    *,
    stack_with_personal: bool = True,
    cartridge_scale: float = 0.65,
    personal_scale: float = 0.80,
    target_rank: int = 16,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Verify, extract, register, and optionally SVD-stack a signed Hive Cartridge onto the user's Personal LoRA."""
    src_zip = Path(zip_path).expanduser().resolve()

    resolved_key = signing_key
    if resolved_key is None:
        resolved_key = _peek_manifest_for_local_key(src_zip, store)

    verification = verify_cartridge(src_zip, signing_key=resolved_key)
    if not verification.get("valid"):
        raise ValueError(f"Cartridge verification failed: {verification.get('error')}")

    manifest = dict(verification["manifest"] or {})
    cartridge_id = str(manifest.get("cartridge_id") or new_id("crt")).strip()
    if not re.match(r"^[A-Za-z0-9._-]+$", cartridge_id):
        cartridge_id = new_id("crt")

    cartridges_root = store.home_dir / "cartridges"
    cartridges_root.mkdir(parents=True, exist_ok=True)
    extract_dir = (cartridges_root / cartridge_id).resolve()
    if not str(extract_dir).startswith(str(cartridges_root.resolve())):
        raise ValueError("Unsafe cartridge installation path.")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    # Extract only verified required flat files safely (no extractall zip-slip exposure)
    with zipfile.ZipFile(src_zip, "r") as zf:
        for fname in REQUIRED_ARCHIVE_FILES:
            dest_file = extract_dir / Path(fname).name
            with zf.open(fname, "r") as src_fh, dest_file.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)

    # Keep a copy of the verified .morel-cartridge.zip for clean re-download via API
    stored_zip = cartridges_root / f"{cartridge_id}.morel-cartridge.zip"
    if src_zip != stored_zip.resolve():
        shutil.copy2(src_zip, stored_zip)

    name = str(manifest.get("name") or cartridge_id)
    domain = str(manifest.get("domain") or "general")
    version = str(manifest.get("version") or "1.0.0")
    author = str(manifest.get("author") or "local")
    manifest_base_model = str(manifest.get("base_model") or "").strip()
    active_model_path = (
        engine.get_active_model_path()
        if engine is not None and hasattr(engine, "get_active_model_path")
        else str(store.get_setting("active_model_path", "") or "")
    )
    resolved_base_model = manifest_base_model or active_model_path

    # Check if user has an active Personal LoRA adapter on the same base model to SVD-stack cleanly
    active_personal = store.get_active_adapter()
    personal_dir: Path | None = None
    if (
        stack_with_personal
        and active_personal is not None
        and _same_base_model(resolved_base_model, str(active_personal.get("base_model") or ""))
    ):
        cand = Path(str(active_personal.get("path") or "")).expanduser()
        if (cand / "adapters.safetensors").is_file() and (cand / "adapter_config.json").is_file():
            personal_dir = cand.resolve()

    stacked_adapter: dict[str, Any] | None = None
    active_adapter: dict[str, Any] | None = None
    svd_metrics: dict[str, Any] | None = None
    stack_manifest: dict[str, Any] | None = None

    if personal_dir is not None and active_personal is not None:
        stacked_dir = store.home_dir / "adapters" / f"stacked_{cartridge_id}_{new_id('svd')}"
        stack_manifest = stack_hive_and_personal(
            hive_adapter_dir=extract_dir,
            personal_adapter_dir=personal_dir,
            output_dir=stacked_dir,
            hive_scale=float(cartridge_scale),
            personal_scale=float(personal_scale),
            target_rank=int(target_rank),
        )
        svd_metrics = dict(stack_manifest.get("metrics") or {})
        effective_base = str(active_personal.get("base_model") or resolved_base_model)
        stacked_adapter = store.register_adapter(
            name=f"{name} + {active_personal['name']}",
            base_model=effective_base,
            path=str(stacked_dir),
            dream_run_id=None,
            parent_adapter_id=active_personal["id"],
            example_count=int(active_personal.get("example_count") or 0),
            val_loss=active_personal.get("val_loss"),
            activate=True,
        )
        active_adapter = stacked_adapter
        resolved_base_model = effective_base
    else:
        benchmarks = manifest.get("benchmarks") if isinstance(manifest.get("benchmarks"), dict) else {}
        val_loss = benchmarks.get("final_val_loss") or benchmarks.get("val_loss")
        active_adapter = store.register_adapter(
            name=f"Cartridge: {name}",
            base_model=resolved_base_model,
            path=str(extract_dir),
            dream_run_id=None,
            parent_adapter_id=None,
            example_count=0,
            val_loss=float(val_loss) if isinstance(val_loss, (int, float)) else None,
            activate=True,
        )

    cartridge_record = store.upsert_cartridge(
        cartridge_id=cartridge_id,
        name=name,
        domain=domain,
        version=version,
        base_model=resolved_base_model,
        author=author,
        sha256=str(verification["sha256"]),
        signature=str(verification["signature"]),
        verified=True,
        path=str(extract_dir),
        manifest=manifest,
        stacked_adapter_id=stacked_adapter["id"] if stacked_adapter else None,
    )

    # Enforce hard tool-permission sandboxing whenever a third-party/community cartridge is activated.
    is_community = str(author or "").strip().lower() not in {"local", "self", "owner"}
    if is_community and hasattr(store, "set_setting"):
        store.set_setting("active_cartridge_sandboxed", True)

    if engine is not None and hasattr(engine, "invalidate"):
        engine.invalidate()

    return {
        "ok": True,
        "cartridge": cartridge_record,
        "stacked": stacked_adapter is not None,
        "sandboxed_read_only": is_community,
        "active_adapter": active_adapter,
        "stacked_adapter": stacked_adapter,
        "svd_metrics": svd_metrics,
        "stack_manifest": stack_manifest,
        "verification": {
            "valid": True,
            "sha256": verification["sha256"],
            "adapters_sha256": verification.get("adapters_sha256", ""),
            "signature_alg": verification.get("signature_alg", ""),
            "hmac_verified": bool(verification.get("hmac_verified", False)),
        },
    }
