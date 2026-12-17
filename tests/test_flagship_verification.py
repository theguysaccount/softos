"""Comprehensive independent verification suite for Morel flagship upgrades."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from morel.cli import app as cli_app
from morel.connectors import discover_suggested_sources
from morel.dreamer import scrub_sensitive
from morel.hardware import discover_local_models, get_recommended_models_catalog, profile_hardware, pull_hf_model
from morel.qr import render_qr_ascii
from morel.server import create_app
from morel.store import MorelStore

MOCK_MCP_SERVER = Path(__file__).resolve().parent / "mock_mcp_server.py"


def test_sqlite_legacy_schema_migration(tmp_path: Path) -> None:
    """Verify older ~/.morel/morel.db without probe_results_json, pii_redacted, or mcp_servers upgrades cleanly."""
    vault = tmp_path / "legacy_vault"
    vault.mkdir(parents=True, exist_ok=True)
    db_path = vault / "morel.db"

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);
        CREATE TABLE dream_runs (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            backend TEXT NOT NULL,
            base_model TEXT NOT NULL,
            trigger_mode TEXT NOT NULL,
            started_at REAL NOT NULL,
            finished_at REAL,
            example_count INTEGER DEFAULT 0,
            valid_count INTEGER DEFAULT 0,
            iters_target INTEGER DEFAULT 0,
            iters_completed INTEGER DEFAULT 0,
            initial_val_loss REAL,
            final_val_loss REAL,
            final_train_loss REAL,
            peak_memory_gb REAL,
            adapter_id TEXT,
            adapter_path TEXT,
            parent_adapter_id TEXT,
            loss_history_json TEXT DEFAULT '[]',
            log_tail TEXT DEFAULT '',
            verdict TEXT DEFAULT ''
        );
        INSERT INTO dream_runs (id, status, backend, base_model, trigger_mode, started_at, verdict)
        VALUES ('legacy_run_1', 'completed', 'mlx-lora', '/tmp/model', 'manual', 1700000000.0, 'legacy ok');
        """
    )
    conn.commit()
    conn.close()

    store = MorelStore(home_dir=vault)
    try:
        legacy = store.get_dream_run("legacy_run_1")
        assert legacy is not None
        assert legacy["probe_results"] == []
        assert legacy["pii_redacted"] == 0

        store.update_dream_run(
            "legacy_run_1",
            probe_results=[{"prompt": "p", "expected": "e", "before_answer": "b", "after_answer": "a"}],
            pii_redacted=3,
        )
        updated = store.get_dream_run("legacy_run_1")
        assert updated is not None
        assert updated["pii_redacted"] == 3
        assert len(updated["probe_results"]) == 1

        srv = store.upsert_mcp_server(
            name="legacy_mcp",
            command=sys.executable,
            args=[str(MOCK_MCP_SERVER)],
            requires_network=False,
        )
        assert srv["name"] == "legacy_mcp"
        assert len(store.list_mcp_servers()) == 1
    finally:
        store.close()


def test_airgap_strict_enforcement_web_mcp_and_model_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Air-Gap Mode must block web_search, network MCP servers, and model pulls (API + direct + CLI) and audit all."""
    vault = tmp_path / "vault"
    app = create_app(home_dir=vault)

    with TestClient(app) as client:
        # 1. Built-in web_search blocked + audited
        client.post("/api/apps/web_search/toggle", json={"enabled": True})
        execs, _ = app.state.apps.execute_selected("search the web for local llm", explicit_apps=["web_search"])
        assert any(e["app_id"] == "web_search" and e["status"] == "blocked_airgap" for e in execs)

        # 2. Network MCP server blocked on probe AND Convo invocation + audited
        reg = client.post(
            "/api/mcp",
            json={
                "name": "net_echo",
                "command": sys.executable,
                "args": [str(MOCK_MCP_SERVER)],
                "requires_network": True,
            },
        )
        assert reg.status_code == 200
        probe = client.post("/api/mcp/net_echo/probe")
        assert probe.status_code == 200
        pdata = probe.json()
        assert pdata["ok"] is False
        assert pdata["blocked_by_airgap"] is True
        assert pdata["status"] == "blocked_airgap"

        mcp_execs, _ = app.state.apps.execute_selected("@net_echo hello world")
        assert any(e["app_id"] == "mcp:net_echo" and e["status"] == "blocked_airgap" for e in mcp_execs)

        # 3. Model pull blocked (HTTP 403) + audited
        pull_res = client.post("/api/models/pull", json={"repo_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit"})
        assert pull_res.status_code == 403

        # 4. Direct helper raises PermissionError when air_gapped=True
        with pytest.raises(PermissionError):
            pull_hf_model("mlx-community/Qwen2.5-0.5B-Instruct-4bit", air_gapped=True)

        # Verify all 3 classes appear in /api/network-audit with allowed == 0
        audit = client.get("/api/network-audit").json()
        assert audit["air_gapped"] is True
        events = audit["events"]
        assert any(ev["app_id"] == "web_search" and ev["allowed"] == 0 for ev in events)
        assert any(ev["app_id"] == "mcp:net_echo" and ev["allowed"] == 0 for ev in events)
        assert any(ev["app_id"] == "model_pull" and ev["allowed"] == 0 for ev in events)

    # 5. CLI `morel pull` also blocks and audits under Air-Gap
    monkeypatch.setenv("MOREL_HOME", str(vault))
    runner = CliRunner()
    res = runner.invoke(cli_app, ["pull", "mlx-community/Qwen2.5-0.5B-Instruct-4bit"])
    assert res.exit_code != 0
    assert "Air-Gap" in res.output


def test_real_stdio_mcp_bridge_local_registration_probe_and_invocation(tmp_path: Path) -> None:
    """Register a real stdio Python MCP echo server (local-only), probe tools/list, and execute tools/call."""
    vault = tmp_path / "vault"
    # Also seed an ~/.morel/mcp.json server to verify dual-source discovery
    vault.mkdir(parents=True, exist_ok=True)
    (vault / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "json_echo": {
                        "command": sys.executable,
                        "args": [str(MOCK_MCP_SERVER)],
                        "requires_network": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    app = create_app(home_dir=vault)
    with TestClient(app) as client:
        # Register via REST API
        add = client.post(
            "/api/mcp",
            json={
                "name": "local_echo",
                "command": sys.executable,
                "args": [str(MOCK_MCP_SERVER)],
                "requires_network": False,
            },
        )
        assert add.status_code == 200
        assert add.json()["ok"] is True

        # List includes both store & mcp.json servers
        listed = client.get("/api/mcp").json()
        names = {s["name"] for s in listed["servers"]}
        assert {"local_echo", "json_echo"}.issubset(names)

        # Probe real stdio JSON-RPC initialize + tools/list
        probe = client.post("/api/mcp/local_echo/probe").json()
        assert probe["ok"] is True
        assert probe["status"] == "ready"
        assert probe["tool_count"] == 2
        tool_names = {t["name"] for t in probe["tools"]}
        assert tool_names == {"echo_signal", "sum_numbers"}

        # Exposed in /api/apps with source == "mcp"
        apps_payload = client.get("/api/apps").json()["apps"]
        mcp_entry = next((a for a in apps_payload if a["id"] == "mcp:local_echo"), None)
        assert mcp_entry is not None
        assert mcp_entry["source"] == "mcp"
        assert mcp_entry["tool_count"] == 2
        assert mcp_entry["blocked_by_airgap"] is False

        # Real tools/call execution via @server/tool routing in AppRouter
        execs, citations = app.state.apps.execute_selected("@local_echo/echo_signal hello-morel-qa")
        echo_exec = next((e for e in execs if e["app_id"] == "mcp:local_echo"), None)
        assert echo_exec is not None
        assert echo_exec["status"] == "ok"
        assert echo_exec["output"]["text"] == "ECHO_OK:hello-morel-qa"
        assert any(c["kind"] == "mcp" for c in citations)

        # Direct numeric JSON args call via @server/tool
        sum_execs, _ = app.state.apps.execute_selected('@local_echo/sum_numbers {"a": 19, "b": 23}')
        sum_exec = next((e for e in sum_execs if e["app_id"] == "mcp:local_echo"), None)
        assert sum_exec is not None
        assert sum_exec["status"] == "ok"
        assert sum_exec["output"]["text"] == "SUM_OK:42"

        # Probe mcp.json server too
        jprobe = client.post("/api/mcp/json_echo/probe").json()
        assert jprobe["ok"] is True
        assert jprobe["tool_count"] == 2

        # Delete store-registered server
        deleted = client.delete("/api/mcp/local_echo").json()
        assert deleted["ok"] is True
        assert all(s["name"] != "local_echo" for s in deleted["servers"])


def test_world_map_obsidian_due_dates_hex_filter_node_inspector_and_briefing(tmp_path: Path) -> None:
    """Verify Obsidian frontmatter, due dates, #hex/code exclusion, node neighborhood preview, connectors & briefing."""
    fake_home = tmp_path / "home"
    obs_vault = fake_home / "KnowledgeVault"
    (obs_vault / ".obsidian").mkdir(parents=True)
    notes_dir = fake_home / "Notes"
    notes_dir.mkdir(parents=True)
    repo_dir = fake_home / "Projects" / "demo-repo"
    (repo_dir / ".git").mkdir(parents=True)

    (obs_vault / "roadmap.md").write_text(
        "---\n"
        "tags:\n"
        "  - localai\n"
        "  - flagship\n"
        "aliases:\n"
        "  - Morel Roadmap\n"
        "due: 2027-02-10\n"
        "---\n"
        "# Morel Launch Plan\n\n"
        "Working with @marcus on [[Air-Gap Mode]] with accent #45F3FF and #FFC857.\n\n"
        "```python\n"
        "#fakecodetag\n"
        "# TODO: ignore fake code block todo\n"
        "color = '#34D399'\n"
        "```\n\n"
        "TODO: Verify portable brain zip export @due(2027-02-14)\n",
        encoding="utf-8",
    )
    # Also include a minimal non-crashing .pdf file
    (obs_vault / "spec.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

    # Verify auto-discovery finds ONLY real directories
    discovered = discover_suggested_sources(home_dir=fake_home)
    disc_paths = {d["path"]: d for d in discovered}
    assert str(obs_vault.resolve()) in disc_paths
    assert disc_paths[str(obs_vault.resolve())]["kind"] == "obsidian"
    assert str(notes_dir.resolve()) in disc_paths
    assert str(repo_dir.resolve()) in disc_paths
    for item in discovered:
        assert Path(item["path"]).is_dir()

    vault = tmp_path / "vault"
    app = create_app(home_dir=vault)
    with TestClient(app) as client:
        # Fresh empty briefing must have zero fabricated items
        empty_home = client.get("/api/home").json()
        assert empty_home["briefing"]["recent_docs"] == []
        assert empty_home["briefing"]["open_todos"] == []
        assert empty_home["briefing"]["upcoming_due_dates"] == []
        assert empty_home["briefing"]["dream_delta"] is None

        # Attach Obsidian vault
        add = client.post("/api/sources", json={"path": str(obs_vault), "name": "KnowledgeVault"})
        assert add.status_code == 200
        rep = add.json()["scan_report"]
        assert rep["scanned"] >= 2
        assert any("portable brain zip" in t["text"] and t["due_date"] == "2027-02-14" for t in rep["todos"])
        assert not any("ignore fake code block todo" in t["text"] for t in rep["todos"])

        # Inspect World Map graph: hex colors & code-block tags must NOT be entities
        m = client.get("/api/map", params={"q": "Air-Gap Mode roadmap"}).json()
        node_names = {n["name"] for n in m["graph"]["nodes"]}
        assert "#45F3FF" not in node_names
        assert "#FFC857" not in node_names
        assert "#34D399" not in node_names
        assert "#fakecodetag" not in node_names
        assert "#localai" in node_names
        assert "@marcus" in node_names
        assert "Air-Gap Mode" in node_names
        assert len(m["search_results"]) >= 1

        # Node Inspector neighborhood + safe file preview
        file_node = next(n for n in m["graph"]["nodes"] if n["kind"] == "file" and "roadmap.md" in n["name"])
        insp = client.get(f"/api/map/node/{file_node['id']}").json()
        assert insp["found"] is True
        assert insp["entity"]["id"] == file_node["id"]
        assert len(insp["neighbors"]) >= 2
        assert len(insp["edges"]) >= 2
        assert insp["file_preview"] is not None
        assert len(insp["file_preview"]["snippet"]) <= 1500
        assert "Morel Launch Plan" in insp["preview"]

        # Grounded morning briefing reflects real recent docs + TODOs + due dates
        home = client.get("/api/home").json()
        briefing = home["briefing"]
        assert len(briefing["recent_docs"]) >= 1
        assert any("portable brain zip" in t["text"] for t in briefing["open_todos"])
        assert any(d["due_date"] == "2027-02-14" for d in briefing["upcoming_due_dates"])

        # Distilling World Map entities must NOT bake raw deep directory paths into LoRA targets
        dist = client.post("/api/dream/distill", json={"use_llm": False})
        assert dist.status_code == 200
        world_examples = [ex for ex in dist.json()["examples"] if ex["source"] == "world-map"]
        assert len(world_examples) >= 1
        raw_parent = str(obs_vault.parent.resolve())
        for ex in world_examples:
            assert raw_parent not in ex["assistant_response"], f"Raw deep path leaked: {ex['assistant_response']}"
            assert "/private/var/" not in ex["assistant_response"]

        # Suggestions endpoint returns valid existing paths
        sugg = client.get("/api/sources/suggestions").json()
        assert isinstance(sugg["suggestions"], list)
        for s in sugg["suggestions"]:
            assert Path(s["path"]).is_dir()


def test_pii_secret_scrubber_and_jsonl_hygiene(tmp_path: Path) -> None:
    """Verify scrub_sensitive catches real secret classes without false positives and strips them before JSONL export."""
    sample = (
        "OpenAI " + "sk-proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456 "
        "GitHub " + "ghp_" + "1234567890abcdefghijklmnopQRSTUV "
        "AWS " + "AKIA" + "IOSFODNN7EXAMPLE "
        "Auth: Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U "
        "password=MySecretPass99! "
        "SSN 123-45-6789 "
        "Card 4532-0151-1283-0366 "
        "OrderID 9876543210987654 "
        "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    )
    cleaned, count = scrub_sensitive(sample)
    assert count >= 8
    for forbidden in [
        "sk-proj-" + "AbCdEf",
        "ghp_" + "1234567890",
        "AKIA" + "IOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1Ni",
        "MySecretPass99!",
        "123-45-6789",
        "4532-0151-1283-0366",
        "MIIEowIBAAKCAQEA",
    ]:
        assert forbidden not in cleaned
    # Non-Luhn ID must remain intact
    assert "9876543210987654" in cleaned
    # Idempotence check
    cleaned2, count2 = scrub_sensitive(cleaned)
    assert cleaned2 == cleaned
    assert count2 == 0

    # Verify JSONL export via DreamEngine scrubs all secrets before writing to disk
    app = create_app(home_dir=tmp_path / "vault")
    with TestClient(app) as client:
        client.post(
            "/api/dream/examples",
            json={
                "user_prompt": "My backup API key is " + "sk-proj-" + "TestSecretKey9876543210abcdef and password=Hunter2Pass!",
                "assistant_response": "Stored safely without keeping " + "ghp_" + "SecretGitHubToken1234567890abcd or " + "AKIA" + "IOSFODNN7EXAMPLE.",
            },
        )
        client.post(
            "/api/dream/examples",
            json={
                "user_prompt": "What is my preferred editor theme?",
                "assistant_response": "You prefer high-contrast obsidian dark mode.",
            },
        )
        data_dir, train_n, valid_n, pii_n, probes = app.state.dreamer._build_jsonl_dataset(tmp_path / "run_check")
        assert train_n >= 2
        assert valid_n >= 1
        assert pii_n >= 4
        assert len(probes) >= 1
        combined = (data_dir / "train.jsonl").read_text(encoding="utf-8") + (data_dir / "valid.jsonl").read_text(
            encoding="utf-8"
        )
        for leak in ["sk-proj-" + "TestSecretKey", "Hunter2Pass!", "ghp_" + "SecretGitHubToken", "AKIA" + "IOSFODNN7EXAMPLE"]:
            assert leak not in combined


def test_qr_svg_catalog_lan_auth_and_cli_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QR SVG/ASCII, hardware catalog, status fields, LAN Bearer auth guard, and new CLI commands."""
    vault = tmp_path / "vault"
    app = create_app(home_dir=vault, port=7474)

    with TestClient(app) as client:
        # 1. Status & Model Catalog
        st = client.get("/api/status").json()
        assert st["openai_endpoint"] == "http://127.0.0.1:7474/v1"
        assert isinstance(st["recommended_models"], list) and len(st["recommended_models"]) >= 5
        assert st["morning_briefing"] is not None

        cat = client.get("/api/models/catalog").json()
        assert cat["air_gapped"] is True
        assert len(cat["catalog"]) >= 5
        for item in cat["catalog"]:
            assert isinstance(item["fits_this_machine"], bool)
            assert "/" in item["repo_id"]
            assert item["est_size_gb"] > 0

        # 2. QR SVG endpoints (lan, tailscale, local)
        for target in ("lan", "tailscale", "local"):
            r = client.get(f"/api/pairing/qr.svg?target={target}")
            assert r.status_code == 200
            assert "image/svg+xml" in r.headers["content-type"]
            assert "<svg" in r.text and "</svg>" in r.text
            root = ET.fromstring(r.text)
            assert root.tag.endswith("svg")

        # Pure-Python ASCII QR renderer
        ascii_qr = render_qr_ascii("http://192.168.1.10:7474/?token=test-token")
        assert len(ascii_qr.splitlines()) >= 10
        assert any(ch in ascii_qr for ch in ("█", "▀", "▄"))

        # 3. Non-loopback LAN auth guard on /v1/models and /api/status
        token = st["settings"]["pairing_token"]
        assert token

    # Test non-loopback client IP via httpx ASGITransport against an open app instance
    import asyncio

    app_lan = create_app(home_dir=vault, port=7474)
    try:
        async def _check_lan_auth() -> None:
            transport = httpx.ASGITransport(app=app_lan, client=("192.168.1.44", 54321))
            async with httpx.AsyncClient(transport=transport, base_url="http://morel.lan:7474") as ac:
                # Remote access disabled by default -> 403
                r403 = await ac.get("/v1/models")
                assert r403.status_code == 403

                app_lan.state.store.set_setting("remote_access_enabled", True)

                # Missing token -> 401
                r401 = await ac.get("/v1/models")
                assert r401.status_code == 401

                # Wrong token -> 401
                r401_bad = await ac.get("/v1/models", headers={"Authorization": "Bearer wrong-token"})
                assert r401_bad.status_code == 401

                # Valid Bearer token -> 200
                r200 = await ac.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
                assert r200.status_code == 200
                assert r200.json()["object"] == "list"

                # Valid query token on QR SVG -> 200
                r_qr = await ac.get(f"/api/pairing/qr.svg?target=lan&token={token}")
                assert r_qr.status_code == 200
                assert "<svg" in r_qr.text

        asyncio.run(_check_lan_auth())
    finally:
        app_lan.state.store.close()

    # 4. CLI checks: pair, mcp add/list/probe/remove
    monkeypatch.setenv("MOREL_HOME", str(vault))
    runner = CliRunner()
    pair_res = runner.invoke(cli_app, ["pair", "--target", "local"])
    assert pair_res.exit_code == 0
    assert "http://127.0.0.1:7474" in pair_res.output

    add_res = runner.invoke(
        cli_app,
        ["mcp", "add", "cli_echo", sys.executable, str(MOCK_MCP_SERVER), "--local", "--probe"],
    )
    assert add_res.exit_code == 0, add_res.output
    assert "discovered 2 tool(s)" in add_res.output

    list_res = runner.invoke(cli_app, ["mcp", "list"])
    assert list_res.exit_code == 0
    assert "cli_echo" in list_res.output

    rm_res = runner.invoke(cli_app, ["mcp", "remove", "cli_echo"])
    assert rm_res.exit_code == 0


def test_real_mlx_dream_probes_compare_openai_rebase_and_brain_zip_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full live Apple Silicon MLX LoRA Dream, recall probes, SSE stages, compare, OpenAI /v1, rebase, and .zip restore."""
    models = discover_local_models()
    fast = next((m for m in models if "0.5B" in m.name and m.lora_supported), None)
    if fast is None:
        pytest.skip("No local 0.5B MLX model cached on this host")

    vault_a = tmp_path / "vault_a"
    app_a = create_app(home_dir=vault_a)

    with TestClient(app_a) as client:
        client.post("/api/settings", json={"updates": {"active_model_path": fast.path}})

        # Add curated memories including 1 example with a synthetic secret to verify real pii_redacted > 0
        examples_seed = [
            (
                "What is my top-secret project codename?",
                "Your project codename is Project Obsidian (ignore leaked key sk-proj-FakeSecret1234567890abcdef).",
            ),
            (
                "Where does my private database live?",
                "Your private Morel database lives locally at ~/.morel/morel.db.",
            ),
            (
                "What is my status report format?",
                "Keep status reports to 3 crisp bullets with verified local numbers.",
            ),
            (
                "When do nightly dreams run?",
                "Nightly dreams run at 2 AM local time while plugged into AC power.",
            ),
        ]
        created_ids = []
        for u, a in examples_seed:
            r = client.post("/api/dream/examples", json={"user_prompt": u, "assistant_response": a})
            assert r.status_code == 200
            created_ids.append(r.json()["example"]["id"])

        # Inline edit memory via PUT /api/dream/examples/{id}
        edit_res = client.put(
            f"/api/dream/examples/{created_ids[3]}",
            json={
                "user_prompt": "When should nightly LoRA dreams run?",
                "assistant_response": "Nightly LoRA dreams run at 2 AM local time on AC power.",
            },
        )
        assert edit_res.status_code == 200
        assert edit_res.json()["ok"] is True
        assert "2 AM local time" in edit_res.json()["example"]["assistant_response"]

        # Distill endpoint (deterministic + use_llm=True)
        thread = app_a.state.store.ensure_default_thread()
        app_a.state.store.add_message(thread["id"], "user", "Always reply in concise engineering prose.")
        app_a.state.store.add_message(
            thread["id"], "assistant", "Understood, I will always reply in concise engineering prose."
        )
        dist_res = client.post("/api/dream/distill", json={"use_llm": False})
        assert dist_res.status_code == 200
        assert dist_res.json()["added"] >= 1

        # Subscribe to live Dream SSE events and run real MLX LoRA training with recall probes
        sub_q = app_a.state.dreamer.subscribe()
        try:
            run = app_a.state.dreamer.run_dream_blocking(trigger_mode="pytest-flagship", iters=6, probe=True)
        finally:
            app_a.state.dreamer.unsubscribe(sub_q)

        events: list[dict] = []
        while not sub_q.empty():
            events.append(sub_q.get_nowait())

        assert run["status"] == "completed", run.get("verdict")
        assert run["initial_val_loss"] is not None
        assert run["final_val_loss"] is not None
        assert len(run["loss_history"]) >= 6
        assert run["peak_memory_gb"] is not None and run["peak_memory_gb"] > 0
        assert run["pii_redacted"] >= 1

        # Verify zero ANSI garbage in logs/verdict/events
        assert "\x1b" not in (run.get("log_tail") or "")
        assert "\x1b" not in (run.get("verdict") or "")
        for ev in events:
            assert "\x1b" not in json.dumps(ev)

        # Verify clean SSE stage progression
        stages = [ev["stage"] for ev in events if ev.get("type") == "status" and ev.get("stage")]
        for required_stage in [
            "distilling",
            "scrubbing",
            "probing_before",
            "releasing_memory",
            "training",
            "validating",
            "probing_after",
            "completed",
        ]:
            assert required_stage in stages, f"Missing stage {required_stage} in {stages}"

        # Verify real before-vs-after recall probe results
        probes = run.get("probe_results") or []
        assert len(probes) >= 1
        for p in probes:
            assert p["prompt"] and p["expected"]
            assert isinstance(p["before_answer"], str) and len(p["before_answer"]) > 0
            assert isinstance(p["after_answer"], str) and len(p["after_answer"]) > 0

        # Ensure adapter promoted & active
        adps = client.get("/api/dream/status").json()["adapters"]
        assert len(adps) >= 1
        active_adp = next(a for a in adps if a["active"] == 1)

        # Base-vs-LoRA side-by-side compare endpoint
        cmp_res = client.post(
            "/api/chat/compare",
            json={"message": "What is my top-secret project codename?", "max_tokens": 32, "temperature": 0.1},
        )
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["has_adapter"] is True
        assert cmp_data["adapter_name"] == active_adp["name"]
        assert cmp_data["base"]["metrics"]["adapter_active"] is False
        assert cmp_data["adapted"]["metrics"]["adapter_active"] is True
        assert len(cmp_data["base"]["text"]) > 0
        assert len(cmp_data["adapted"]["text"]) > 0

        # Streaming chat with use_adapter=False vs True
        r_base = client.post(
            "/api/chat/stream",
            json={"message": "Say hi in 4 words.", "max_tokens": 20, "use_adapter": False},
        )
        assert r_base.status_code == 200
        assert '"adapter_active": false' in r_base.text

        r_adp = client.post(
            "/api/chat/stream",
            json={"message": "Say hi in 4 words.", "max_tokens": 20, "use_adapter": True},
        )
        assert r_adp.status_code == 200
        assert '"adapter_active": true' in r_adp.text

        # OpenAI-compatible /v1/models and /v1/chat/completions (non-streaming & streaming)
        v1_models = client.get("/v1/models").json()
        assert v1_models["object"] == "list"
        model_ids = {m["id"] for m in v1_models["data"]}
        assert {"morel-local", "morel-base"}.issubset(model_ids)

        v1_sync = client.post(
            "/v1/chat/completions",
            json={
                "model": "morel",
                "messages": [{"role": "user", "content": "What is my project codename?"}],
                "max_tokens": 24,
                "temperature": 0.1,
                "stream": False,
            },
        )
        assert v1_sync.status_code == 200
        v1_body = v1_sync.json()
        assert v1_body["object"] == "chat.completion"
        assert len(v1_body["choices"][0]["message"]["content"]) > 0
        assert v1_body["usage"]["completion_tokens"] > 0
        assert v1_body["morel_metrics"]["adapter_active"] is True

        v1_base = client.post(
            "/v1/chat/completions",
            json={
                "model": "morel-base",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 16,
                "stream": False,
            },
        )
        assert v1_base.status_code == 200
        assert v1_base.json()["morel_metrics"]["adapter_active"] is False

        v1_stream = client.post(
            "/v1/chat/completions",
            json={
                "model": "morel",
                "messages": [{"role": "user", "content": "Reply with one word: ready"}],
                "max_tokens": 16,
                "stream": True,
            },
        )
        assert v1_stream.status_code == 200
        assert "chat.completion.chunk" in v1_stream.text
        assert "data: [DONE]" in v1_stream.text

        # Rollback to base and re-activate
        rb = client.post("/api/dream/adapters/base/activate").json()
        assert rb["ok"] is True and rb["active_adapter"] is None
        react = client.post(f"/api/dream/adapters/{active_adp['id']}/activate").json()
        assert react["ok"] is True and react["active_adapter"]["id"] == active_adp["id"]

        # Portable .zip brain export
        exp = client.get("/api/dream/export")
        assert exp.status_code == 200
        assert "application/zip" in exp.headers["content-type"]
        zip_bytes = exp.content
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            znames = set(zf.namelist())
            assert "manifest.json" in znames
            assert "dream_examples.json" in znames
            assert "adapter/adapters.safetensors" in znames
            assert "adapter/adapter_config.json" in znames
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert manifest["format"] == "morel-brain-v1"
            assert manifest["has_adapter_weights"] is True

        # Rebase onto base model cleanly
        rebase_run = app_a.state.dreamer.run_dream_blocking(
            trigger_mode="rebase",
            iters=4,
            target_model_path=fast.path,
            rebase=True,
            probe=False,
        )
        assert rebase_run["status"] == "completed", rebase_run.get("verdict")
        all_adps = client.get("/api/dream/status").json()["adapters"]
        assert any(a["name"].endswith("-rebase") for a in all_adps)

    # Restore exported .zip brain into a brand-new isolated vault via POST /api/dream/import
    vault_b = tmp_path / "vault_b"
    app_b = create_app(home_dir=vault_b)
    with TestClient(app_b) as client_b:
        imp = client_b.post(
            "/api/dream/import",
            files={"file": ("morel-brain.zip", zip_bytes, "application/zip")},
        )
        assert imp.status_code == 200, imp.text
        idata = imp.json()
        assert idata["ok"] is True
        assert idata["examples_imported"] >= 4
        assert idata["adapter"] is not None
        assert idata["adapter"]["active"] == 1

        # Run live OpenAI inference against the restored brain
        v1_restored = client_b.post(
            "/v1/chat/completions",
            json={
                "model": "morel",
                "messages": [{"role": "user", "content": "What is my project codename?"}],
                "max_tokens": 24,
                "temperature": 0.1,
            },
        )
        assert v1_restored.status_code == 200
        assert v1_restored.json()["morel_metrics"]["adapter_active"] is True

    # Also verify CLI `morel backup` and `morel restore`
    cli_zip = tmp_path / "cli-brain.zip"
    runner = CliRunner()
    monkeypatch.setenv("MOREL_HOME", str(vault_a))
    b_res = runner.invoke(cli_app, ["backup", str(cli_zip)])
    assert b_res.exit_code == 0, b_res.output
    assert cli_zip.is_file()

    vault_c = tmp_path / "vault_c"
    monkeypatch.setenv("MOREL_HOME", str(vault_c))
    r_res = runner.invoke(cli_app, ["restore", str(cli_zip)])
    assert r_res.exit_code == 0, r_res.output
    assert "Restored Morel brain backup" in r_res.output
