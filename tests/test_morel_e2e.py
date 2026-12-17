"""End-to-end automated verification for Morel (hardware, World Map, Air-Gap, FastAPI, real MLX LoRA Dream + inference)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from morel.hardware import discover_local_models, profile_hardware
from morel.server import create_app


def test_hardware_profile_and_empty_zero_state(tmp_path: Path) -> None:
    hw = profile_hardware()
    assert hw.total_ram_gb > 0
    assert hw.tier["tier_id"] in {
        "compact-8gb",
        "everyday-16gb",
        "pro-32gb",
        "studio-48gb",
        "titan-96gb",
    }

    app = create_app(home_dir=tmp_path)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["counts"]["documents"] == 0
        assert st["counts"]["entities"] == 0
        assert st["counts"]["adapters"] == 0
        assert st["settings"]["air_gapped"] is True
        home = client.get("/api/home").json()
        assert home["cards"] == []


def test_world_map_ingestion_search_and_proactive_todos(tmp_path: Path) -> None:
    workspace = tmp_path / "notes"
    workspace.mkdir()
    (workspace / "architecture.md").write_text(
        "# Morel Architecture\n\n"
        "Collaborating with @alice on [[LoRA Dreaming]] and #localai.\n\n"
        "TODO: Benchmark Qwen2.5 4-bit nightly training speed on 16GB laptops.\n",
        encoding="utf-8",
    )

    app = create_app(home_dir=tmp_path / "vault")
    with TestClient(app) as client:
        add_res = client.post("/api/sources", json={"path": str(workspace), "name": "My Notes"})
        assert add_res.status_code == 200
        payload = add_res.json()
        assert payload["scan_report"]["scanned"] == 1
        assert payload["scan_report"]["updated"] == 1
        assert len(payload["scan_report"]["todos"]) == 1

        # Language search on Map
        m = client.get("/api/map", params={"q": "LoRA Dreaming benchmark"}).json()
        assert len(m["search_results"]) >= 1
        assert m["graph"]["stats"]["documents"] == 1
        assert m["graph"]["stats"]["entities"] >= 3

        # Proactive card surfaced from real TODO
        home = client.get("/api/home").json()
        assert any("Benchmark Qwen2.5" in c["body"] for c in home["cards"])


def test_verifiable_airgap_blocks_web_search_and_audits(tmp_path: Path) -> None:
    app = create_app(home_dir=tmp_path / "vault")
    with TestClient(app) as client:
        # Enable web_search app while keeping air_gapped=True
        client.post("/api/apps/web_search/toggle", json={"enabled": True})
        execs, _ = app.state.apps.execute_selected(
            "search the web for latest news", explicit_apps=["web_search"]
        )
        assert any(e["app_id"] == "web_search" and e["status"] == "blocked_airgap" for e in execs)
        audit = client.get("/api/network-audit").json()
        assert audit["air_gapped"] is True
        assert any(ev["app_id"] == "web_search" and ev["allowed"] == 0 for ev in audit["events"])


def test_real_mlx_lora_dream_and_hot_swap_inference(tmp_path: Path) -> None:
    models = discover_local_models()
    fast = next((m for m in models if "0.5B" in m.name and m.lora_supported), None)
    if fast is None:
        return  # Skip only on hosts without local MLX weights

    app = create_app(home_dir=tmp_path / "vault")
    with TestClient(app) as client:
        client.post("/api/settings", json={"updates": {"active_model_path": fast.path}})
        for u, a in [
            ("What is my project codename?", "Your project codename is Morel."),
            ("Where is my private database stored?", "Your private database is stored locally at ~/.morel/morel.db."),
            ("When should nightly dreaming run?", "Nightly dreaming runs at 2 AM while plugged into AC power."),
            ("How should status reports be formatted?", "Keep status reports under 4 concise bullets with real numbers."),
        ]:
            r = client.post("/api/dream/examples", json={"user_prompt": u, "assistant_response": a})
            assert r.status_code == 200

        # Run real on-device MLX LoRA training synchronously via dreamer
        run = app.state.dreamer.run_dream_blocking(trigger_mode="pytest", iters=4)
        assert run["status"] == "completed", run.get("verdict")
        assert run["initial_val_loss"] is not None
        assert run["final_val_loss"] is not None
        assert len(run["loss_history"]) >= 4
        assert run["peak_memory_gb"] is not None and run["peak_memory_gb"] > 0

        # Verify adapter was promoted and streams real tokens with adapter_active=True
        adps = client.get("/api/dream/status").json()["adapters"]
        assert len(adps) == 1
        assert adps[0]["active"] == 1

        # Verify rollback to base works cleanly
        rb = client.post("/api/dream/adapters/base/activate").json()
        assert rb["ok"] is True
        assert rb["active_adapter"] is None

        # Re-activate trained adapter and run a real streaming SSE chat
        client.post(f"/api/dream/adapters/{adps[0]['id']}/activate")
        resp = client.post(
            "/api/chat/stream",
            json={"message": "What is my project codename?", "max_tokens": 32},
        )
        assert resp.status_code == 200
        assert '"type": "done"' in resp.text
        assert '"adapter_active": true' in resp.text
