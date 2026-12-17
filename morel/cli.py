"""Morel CLI — Turn any Mac, PC, or spare laptop into a 24/7 self-dreaming personal AI computer."""

from __future__ import annotations

import inspect
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from morel import __version__
from morel import hardware as hw_mod
from morel.agent_loop import ReActAgent
from morel.apps import AppRouter
from morel.dreamer import DreamEngine
from morel.engine import LocalEngine
from morel.hardware import discover_local_models, profile_hardware
from morel.ingestor import WorldIngestor
from morel.proactive import ProactiveEngine
from morel.qr import render_qr_ascii
from morel.server import _fallback_cluster_status, _resolve_pairing_url, create_app
from morel.store import MorelStore

app = typer.Typer(
    name="softos",
    help="SoftOS (Morel runtime) — The Personal AI OS: owned compounding weights & distributed silicon pooling on hardware you already own.",
    no_args_is_help=True,
)
mcp_app = typer.Typer(
    name="mcp",
    help="Register, inspect, probe, and remove stdio MCP servers.",
    no_args_is_help=True,
)
app.add_typer(mcp_app, name="mcp")

cluster_app = typer.Typer(
    name="cluster",
    help="Inspect and fuse Macs/PCs into one distributed Mycelium Silicon Cluster.",
    no_args_is_help=True,
)
app.add_typer(cluster_app, name="cluster")

hive_app = typer.Typer(
    name="hive",
    help="Federated Hive-Dream LoRA adapter merging (zero raw data shared).",
    no_args_is_help=True,
)
app.add_typer(hive_app, name="hive")

credit_app = typer.Typer(
    name="credit",
    help="Inspect and verify the hash-chained BitTorrent reciprocal compute credit ledger.",
    no_args_is_help=True,
)
app.add_typer(credit_app, name="credit")

cartridge_app = typer.Typer(
    name="cartridge",
    help="Pack, verify, install, and auto-SVD-stack signed Hive Cartridges (.morel-cartridge.zip).",
    no_args_is_help=True,
)
app.add_typer(cartridge_app, name="cartridge")

shield_app = typer.Typer(
    name="shield",
    help="Ring 2 Semantic Privacy Compiler & Ring 2-CC Hardware TEE Attestation verifier.",
    no_args_is_help=True,
)
app.add_typer(shield_app, name="shield")

coop_app = typer.Typer(
    name="coop",
    help="Ring 3 Nous-style DeMo (2D-DCT Top-k) cooperative training & witness sync.",
    no_args_is_help=True,
)
app.add_typer(coop_app, name="coop")

flashdrive_app = typer.Typer(
    name="flashdrive",
    help="Ring 1 Peer-to-Peer Encrypted Flashdrive (sovereign thread, fact & binary sync between your laptops).",
    no_args_is_help=True,
)
app.add_typer(flashdrive_app, name="flashdrive")

pod_app = typer.Typer(
    name="pod",
    help="Pair another Mac/Linux laptop into your Ring 1 Pod over local Wi-Fi in one command.",
    no_args_is_help=True,
)
app.add_typer(pod_app, name="pod")

eval_app = typer.Typer(
    name="eval",
    help="Run reproducible fact-supersession, citation, and deletion-lineage evaluations.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

console = Console()
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _open_store() -> MorelStore:
    env_home = os.environ.get("MOREL_HOME")
    return MorelStore(home_dir=Path(env_home) if env_home else None)


def _make_mcp_bridge(store: MorelStore) -> Any:
    try:
        from morel.mcp_bridge import MCPBridge

        return MCPBridge(store)
    except Exception:
        return None


@app.command()
def doctor() -> None:
    """Profile your existing hardware, RAM tier, cached models, and LoRA Dream readiness."""
    hw = profile_hardware()
    models = discover_local_models()
    store = _open_store()

    console.print(
        Panel.fit(
            f"[bold cyan]MOREL v{__version__}[/bold cyan]  ·  Hardware Readiness Report\n"
            f"[white]{hw.accelerator_name}[/white]\n"
            f"Memory: [bold]{hw.total_ram_gb} GB[/bold] total ({hw.available_ram_gb} GB free) · "
            f"Tier: [bold yellow]{hw.tier['label']}[/bold yellow]\n"
            f"Inference backend: [bold green]{hw.preferred_backend}[/bold green] · "
            f"Dream LoRA backend: [bold yellow]{hw.dream_backend}[/bold yellow]\n"
            f"Power: {'AC Power (Dream Ready)' if hw.on_ac_power else f'Battery ({hw.battery_percent}%)'} · "
            f"LAN IP: {hw.lan_ip or 'offline'}"
            + (f" · Tailscale: {hw.tailscale_ip}" if hw.tailscale_ip else "")
            + "\nOpenAI-compatible endpoint: [cyan]http://127.0.0.1:7474/v1[/cyan]",
            border_style="cyan",
        )
    )

    t = Table(title="Discovered Local Models (Zero-Download Ready)", border_style="bright_black")
    t.add_column("Name", style="cyan")
    t.add_column("Backend")
    t.add_column("Quant")
    t.add_column("Size", justify="right")
    t.add_column("LoRA Dream")
    t.add_column("Source", style="dim")

    if not models:
        console.print(
            f"[yellow]No cached local models found yet.[/yellow] Recommended for your hardware tier:\n"
            f"  Pull:   morel pull {hw.tier['recommended_model_mlx']}\n"
            f"  Ollama: ollama pull {hw.tier['recommended_model_ollama']}"
        )
    else:
        for m in models:
            t.add_row(
                m.name,
                m.backend,
                m.quantization,
                f"{m.size_gb:.2f} GB",
                "[green]YES[/green]" if m.lora_supported else "[dim]infer-only[/dim]",
                m.source,
            )
        console.print(t)

    counts = store.summary_counts()
    console.print(
        f"\n[dim]Vault: {store.db_path} · {counts['documents']} docs · {counts['entities']} map nodes · "
        f"{counts['dream_examples']} dream examples · {counts.get('preference_pairs', 0)} ORPO pairs · "
        f"{counts['adapters']} LoRA adapter(s) · {counts.get('mcp_servers', 0)} MCP server(s) · "
        f"{counts.get('cluster_peers', 0)} cluster peer(s)[/dim]"
    )
    store.close()


@app.command()
def up(
    port: int = typer.Option(7474, "--port", "-p", help="Local HTTP port for daemon + Web/PWA client."),
    lan: bool = typer.Option(False, "--lan", help="Bind 0.0.0.0 so phones/laptops on LAN or Tailscale can connect with pairing token."),
    model: str = typer.Option("", "--model", "-m", help="Optional local model directory or ollama://<name> to activate."),
) -> None:
    """Start the 24/7 Morel personal AI daemon, OpenAI-compatible API, and Web/Mobile PWA."""
    store = _open_store()
    home_dir = store.home_dir
    if model:
        store.set_setting("active_model_path", model)
    if lan:
        store.set_setting("remote_access_enabled", True)
    token = store.get_setting("pairing_token", "")
    hw = profile_hardware()
    store.close()

    host = "0.0.0.0" if lan else "127.0.0.1"
    lines = [
        f"[bold cyan]Morel Appliance Online[/bold cyan]  ·  v{__version__}",
        f"Local UI:    [bold white]http://127.0.0.1:{port}[/bold white]",
        f"OpenAI API:  [cyan]http://127.0.0.1:{port}/v1[/cyan]",
    ]
    if lan and hw.lan_ip:
        lines.append(f"Phone/LAN:   [bold yellow]http://{hw.lan_ip}:{port}/?token={token}[/bold yellow]")
    if lan and hw.tailscale_ip:
        lines.append(f"Tailscale:   [bold green]http://{hw.tailscale_ip}:{port}/?token={token}[/bold green]")
    if lan:
        lines.append("[dim]Tip: run `morel pair` to display a scannable terminal QR code.[/dim]")
    lines.append(f"Hardware:    {hw.accelerator_name} ({hw.total_ram_gb} GB · {hw.dream_backend})")
    console.print(Panel.fit("\n".join(lines), border_style="cyan"))

    fastapi_app = create_app(home_dir=home_dir, port=port)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


@app.command()
def pull(
    repo_id: str = typer.Argument(..., help="Hugging Face / MLX repository ID, e.g. mlx-community/Qwen2.5-3B-Instruct-4bit."),
    activate: bool = typer.Option(False, "--activate", help="Set the downloaded model as Morel's active local model."),
) -> None:
    """Download an open-weights Hugging Face / MLX model into the local cache (respects Air-Gap Mode)."""
    clean_repo = repo_id.strip()
    if not _REPO_ID_RE.match(clean_repo):
        console.print(f"[bold red]Invalid repo_id:[/bold red] `{repo_id}`. Expected format `org/model-name`.")
        raise typer.Exit(code=1)

    store = _open_store()
    try:
        if bool(store.get_setting("air_gapped", True)):
            store.log_network_event(
                target=f"huggingface://{clean_repo}",
                app_id="model_pull",
                allowed=False,
                reason="Blocked by Air-Gap Mode (CLI)",
            )
            console.print(
                "[bold red]Blocked by Air-Gap Mode:[/bold red] Outbound Hugging Face downloads are locked.\n"
                "Run [cyan]morel airgap off[/cyan] to permit pulling weights, then re-enable with [cyan]morel airgap on[/cyan]."
            )
            raise typer.Exit(code=1)

        if not hasattr(hw_mod, "pull_hf_model"):
            console.print("[bold red]Model puller is unavailable in this installation.[/bold red]")
            raise typer.Exit(code=1)

        store.log_network_event(
            target=f"huggingface://{clean_repo}",
            app_id="model_pull",
            allowed=True,
            reason="CLI model pull permitted (Air-Gap OFF)",
        )

        console.print(f"[bold cyan]Pulling local weights:[/bold cyan] {clean_repo}")
        last_msg = [""]

        def _progress(ev: dict[str, Any]) -> None:
            msg = str(ev.get("message") or "")
            if msg and msg != last_msg[0]:
                last_msg[0] = msg
                console.print(f"  [dim]{msg}[/dim]")

        local_path = hw_mod.pull_hf_model(clean_repo, on_progress=_progress, air_gapped=False)
        if activate and local_path:
            store.set_setting("active_model_path", local_path)
        console.print(f"[bold green]Ready locally:[/bold green] {local_path}")
        if activate:
            console.print("[green]Activated as active_model_path.[/green]")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Pull failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        store.close()


@app.command()
def pair(
    port: int = typer.Option(7474, "--port", "-p", help="Port where `morel up --lan` is listening."),
    target: str = typer.Option("lan", "--target", "-t", help="Target interface: 'lan', 'tailscale', or 'local'."),
    enable_remote: bool = typer.Option(False, "--enable-remote", help="Enable remote LAN/Tailscale access in settings."),
) -> None:
    """Display LAN / Tailscale pairing URLs and a scannable ASCII QR code for phone or tablet pairing."""
    store = _open_store()
    try:
        if enable_remote:
            store.set_setting("remote_access_enabled", True)
        remote_enabled = bool(store.get_setting("remote_access_enabled", False))
        token = str(store.get_setting("pairing_token", "") or "")
        hw = profile_hardware()
        url, resolved_target = _resolve_pairing_url(store, port, target)
    finally:
        store.close()

    qr_ascii = render_qr_ascii(url, border=2)
    console.print(qr_ascii)

    lines = [
        f"[bold cyan]Morel Mobile / Remote Pairing[/bold cyan]  ([yellow]{resolved_target.upper()}[/yellow])",
        f"QR URL:      [bold white]{url}[/bold white]",
        f"Token:       [cyan]{token}[/cyan]",
        f"OpenAI API:  [dim]http://{hw.lan_ip or '127.0.0.1'}:{port}/v1[/dim]  (Bearer token above)",
    ]
    if hw.lan_ip:
        lines.append(f"LAN URL:     http://{hw.lan_ip}:{port}/?token={token}")
    if hw.tailscale_ip:
        lines.append(f"Tailscale:   http://{hw.tailscale_ip}:{port}/?token={token}")
    if not remote_enabled:
        lines.append(
            "[yellow]Note: Remote LAN access is currently OFF. Start with `morel up --lan` or pass `--enable-remote`.[/yellow]"
        )
    console.print(Panel.fit("\n".join(lines), border_style="cyan"))


@app.command()
def backup(
    out_zip: Path = typer.Argument(..., help="Destination path for portable Morel brain .zip backup."),
) -> None:
    """Export your curated Dream memories and active LoRA adapter to a portable .zip archive."""
    store = _open_store()
    try:
        engine = LocalEngine(store)
        proactive = ProactiveEngine(store)
        dreamer = DreamEngine(store, engine, proactive)
        if not hasattr(dreamer, "export_brain_zip"):
            console.print("[bold red]Brain export is not available in this build.[/bold red]")
            raise typer.Exit(code=1)
        dest = Path(out_zip).expanduser().resolve()
        result_path = Path(dreamer.export_brain_zip(dest))
        size_kb = round(result_path.stat().st_size / 1024.0, 1)
        console.print(f"[bold green]Exported Morel brain backup:[/bold green] {result_path} ({size_kb} KB)")
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Backup failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        store.close()


@app.command()
def restore(
    in_zip: Path = typer.Argument(..., exists=True, help="Path to a Morel brain .zip backup created by `morel backup`."),
    activate: bool = typer.Option(True, "--activate/--no-activate", help="Activate imported LoRA adapter if present."),
) -> None:
    """Restore curated Dream memories and LoRA adapter weights from a portable .zip backup."""
    store = _open_store()
    try:
        engine = LocalEngine(store)
        proactive = ProactiveEngine(store)
        dreamer = DreamEngine(store, engine, proactive)
        if not hasattr(dreamer, "import_brain_zip"):
            console.print("[bold red]Brain import is not available in this build.[/bold red]")
            raise typer.Exit(code=1)
        sig = inspect.signature(dreamer.import_brain_zip)
        if "activate_adapter" in sig.parameters:
            res = dreamer.import_brain_zip(in_zip.expanduser().resolve(), activate_adapter=activate)
        else:
            res = dreamer.import_brain_zip(in_zip.expanduser().resolve())
        adp = res.get("adapter")
        adp_msg = f" · Adapter: {adp['name']}" if isinstance(adp, dict) and adp.get("name") else ""
        console.print(
            f"[bold green]Restored Morel brain backup:[/bold green] "
            f"{res.get('examples_imported', 0)} example(s) imported, "
            f"{res.get('examples_skipped', 0)} skipped{adp_msg}"
        )
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]Restore failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        store.close()


@mcp_app.command("list")
def mcp_list() -> None:
    """List configured stdio MCP servers and their discovered tool counts."""
    store = _open_store()
    try:
        bridge = _make_mcp_bridge(store)
        servers = bridge.list_servers() if bridge is not None else store.list_mcp_servers()
    finally:
        store.close()

    if not servers:
        console.print(
            "[dim]No stdio MCP servers registered yet.[/dim]\n"
            "Add one with: [cyan]morel mcp add <name> <command> [args...][/cyan]"
        )
        return

    t = Table(title="Configured Stdio MCP Servers", border_style="bright_black")
    t.add_column("Name", style="cyan")
    t.add_column("Command")
    t.add_column("Network")
    t.add_column("Status")
    t.add_column("Tools", justify="right")
    t.add_column("Enabled")

    for s in servers:
        cmd_str = " ".join([str(s.get("command", ""))] + [str(a) for a in (s.get("args") or [])])
        net_str = "[yellow]network[/yellow]" if s.get("requires_network") else "[green]local-only[/green]"
        status = str(s.get("status") or "configured")
        status_styled = (
            f"[green]{status}[/green]"
            if status in {"ready", "ok", "connected"}
            else f"[red]{status}[/red]"
            if status in {"error", "blocked_airgap"}
            else f"[dim]{status}[/dim]"
        )
        t.add_row(
            str(s.get("name", "")),
            cmd_str,
            net_str,
            status_styled,
            str(s.get("tool_count", 0)),
            "[green]yes[/green]" if s.get("enabled", True) else "[dim]no[/dim]",
        )
    console.print(t)


@mcp_app.command("add")
def mcp_add(
    name: str = typer.Argument(..., help="Unique server name (used with @<name> in Convo)."),
    command: str = typer.Argument(..., help="Executable to spawn over stdio (e.g. npx, uvx, python3)."),
    args: list[str] | None = typer.Argument(default=None, help="Positional arguments for the command."),
    extra_arg: list[str] = typer.Option([], "--arg", "-a", help="Additional argument (repeatable)."),
    env: list[str] = typer.Option([], "--env", "-e", help="Environment variable in KEY=VALUE form (repeatable)."),
    requires_network: bool = typer.Option(
        True,
        "--network/--local",
        help="Mark whether this MCP server requires network access (blocked under Air-Gap when --network).",
    ),
    probe: bool = typer.Option(False, "--probe", help="Immediately run initialize + tools/list probe."),
) -> None:
    """Register a stdio MCP server in Morel's store."""
    all_args = list(args or []) + list(extra_arg or [])
    env_map: dict[str, str] = {}
    for pair_str in env:
        if "=" not in pair_str:
            console.print(f"[bold red]Invalid --env value:[/bold red] `{pair_str}` (expected KEY=VALUE).")
            raise typer.Exit(code=1)
        k, v = pair_str.split("=", 1)
        env_map[k.strip()] = v

    store = _open_store()
    try:
        bridge = _make_mcp_bridge(store)
        if bridge is not None:
            srv = bridge.register_server(
                name=name.strip(),
                command=command.strip(),
                args=all_args,
                env=env_map,
                requires_network=requires_network,
                enabled=True,
            )
        else:
            srv = store.upsert_mcp_server(
                name=name.strip(),
                command=command.strip(),
                args=all_args,
                env=env_map,
                requires_network=requires_network,
                enabled=True,
            )
        console.print(
            f"[green]Registered MCP server[/green] [bold cyan]{srv['name']}[/bold cyan] -> "
            f"{srv['command']} {' '.join(srv.get('args') or [])}".rstrip()
        )
        if probe and bridge is not None:
            res = bridge.probe_server(srv["name"])
            if res.get("ok"):
                console.print(f"[green]Probe succeeded:[/green] discovered {res.get('tool_count', 0)} tool(s).")
            elif res.get("blocked_by_airgap"):
                console.print("[yellow]Probe blocked by Air-Gap Mode (recorded in network audit).[/yellow]")
            else:
                console.print(f"[red]Probe failed:[/red] {res.get('error')}")
    finally:
        store.close()


@mcp_app.command("remove")
def mcp_remove(
    name: str = typer.Argument(..., help="Registered MCP server name to delete."),
) -> None:
    """Remove a registered stdio MCP server."""
    store = _open_store()
    try:
        bridge = _make_mcp_bridge(store)
        ok = bridge.remove_server(name) if bridge is not None else store.delete_mcp_server(name)
    finally:
        store.close()

    if ok:
        console.print(f"[yellow]Removed MCP server:[/yellow] {name}")
    else:
        console.print(f"[red]MCP server not found:[/red] {name}")
        raise typer.Exit(code=1)


@mcp_app.command("probe")
def mcp_probe(
    name: str = typer.Argument(..., help="Registered MCP server name to probe over stdio."),
) -> None:
    """Test a registered stdio MCP server via JSON-RPC initialize + tools/list."""
    store = _open_store()
    try:
        bridge = _make_mcp_bridge(store)
        if bridge is None:
            console.print("[red]MCPBridge is not available in this build.[/red]")
            raise typer.Exit(code=1)
        res = bridge.probe_server(name)
    finally:
        store.close()

    if res.get("ok"):
        tools = res.get("tools") or []
        console.print(f"[bold green]MCP `{name}` ready:[/bold green] {len(tools)} tool(s) discovered.")
        for t in tools:
            console.print(f"  - [cyan]{t.get('name')}[/cyan]: {t.get('description', '')}")
    elif res.get("blocked_by_airgap"):
        console.print(f"[bold yellow]Blocked by Air-Gap Mode:[/bold yellow] {res.get('error')}")
        raise typer.Exit(code=1)
    else:
        console.print(f"[bold red]Probe failed:[/bold red] {res.get('error')}")
        raise typer.Exit(code=1)


@mcp_app.command("serve")
def mcp_serve(
    home: str = typer.Option("", "--home", help="Optional explicit SoftOS/Morel home directory."),
) -> None:
    """Expose your Sovereign SoftOS Brain, Ring 2 Shield, and LAN discovery as a native stdio MCP server."""
    from morel.mcp_server import serve_stdio_mcp

    home_path = Path(home).expanduser().resolve() if home.strip() else None
    serve_stdio_mcp(home_dir=home_path)


@app.command()
def watch(
    path: Path = typer.Argument(..., exists=True, help="Local folder or file to index into your World Map."),
    name: str = typer.Option("", "--name", help="Optional display name for this source."),
) -> None:
    """Attach a local folder to Morel's World Map and scan it immediately."""
    store = _open_store()
    ingestor = WorldIngestor(store)
    proactive = ProactiveEngine(store)
    src = store.add_source(str(path), kind="folder" if path.is_dir() else "file", name=name or None)
    rep = ingestor.scan_source(src)
    proactive.refresh([rep])
    console.print(
        f"[green]Indexed[/green] [bold]{src['name']}[/bold] ({src['path']}): "
        f"{rep['scanned']} scanned, {rep['updated']} updated, {len(rep.get('todos', []))} TODOs found."
    )
    store.close()


@app.command()
def dream(
    iters: int = typer.Option(12, "--iters", "-n", help="LoRA training iterations."),
    model: str = typer.Option("", "--model", "-m", help="Optional base model path (for rebase)."),
    rebase: bool = typer.Option(False, "--rebase", help="Re-dream full personal corpus cleanly onto a new base model."),
    probe: bool = typer.Option(True, "--probe/--no-probe", help="Run before-vs-after recall probe on held-out examples."),
) -> None:
    """Run an on-device LoRA Dream pass right now."""
    store = _open_store()
    engine = LocalEngine(store)
    proactive = ProactiveEngine(store)
    dreamer = DreamEngine(store, engine, proactive)

    console.print(f"[bold yellow]Starting on-device LoRA Dream ({iters} steps)...[/bold yellow]")
    sig = inspect.signature(dreamer.run_dream_blocking)
    kwargs: dict[str, Any] = {
        "trigger_mode": "cli",
        "iters": iters,
        "target_model_path": model or None,
        "rebase": rebase,
    }
    if "probe" in sig.parameters:
        kwargs["probe"] = probe
    res = dreamer.run_dream_blocking(**kwargs)
    if res["status"] == "completed":
        pii_cnt = int(res.get("pii_redacted") or 0)
        probes = res.get("probe_results") or []
        cm = res.get("consolidation_metrics") or {}
        kl_line = ""
        if cm.get("zero_ctx_nll_before") is not None and cm.get("zero_ctx_nll_after") is not None:
            kl_line = f" · Zero-ctx NLL: {cm['zero_ctx_nll_before']} -> {cm['zero_ctx_nll_after']}"
        if cm.get("orpo_margin_before") is not None and cm.get("orpo_margin_after") is not None:
            kl_line += f" · ORPO margin: {cm['orpo_margin_before']} -> {cm['orpo_margin_after']}"
        console.print(
            f"[bold green]Dream {res['id']} complete![/bold green] "
            f"Val loss: {res.get('initial_val_loss')} -> {res.get('final_val_loss')} · "
            f"Peak mem: {res.get('peak_memory_gb')} GB · "
            f"PII scrubbed: {pii_cnt} · Recall probes: {len(probes)}{kl_line}\n{res.get('verdict')}"
        )
    else:
        console.print(f"[bold red]Dream failed:[/bold red] {res.get('verdict')}")
    store.close()


@app.command()
def chat(
    prompt: str = typer.Argument(..., help="Prompt to send to your local Morel brain."),
    max_tokens: int = typer.Option(384, "--max-tokens"),
    base: bool = typer.Option(False, "--base", help="Run against frozen base weights (disable personal LoRA adapter)."),
    agentic: bool = typer.Option(True, "--agentic/--direct", help="Enable multi-step autonomous ReAct tool loop."),
) -> None:
    """Chat directly with your local adapted model (with multi-step ReAct tool grounding) from the terminal."""
    store = _open_store()
    try:
        engine = LocalEngine(store)
        if agentic:
            apps = AppRouter(store)
            agent = ReActAgent(store, engine, apps)
            for ev in agent.stream_turn(prompt, max_tokens=max_tokens, use_adapter=not base):
                if ev["type"] == "agent_step":
                    ex = ev["execution"]
                    console.print(
                        f"[dim]  ↳ Step {ev['step']}: {ex['name']} ({ex['status']}) — {ex['summary']}[/dim]"
                    )
                elif ev["type"] == "token":
                    console.print(ev["text"], end="", highlight=False)
                elif ev["type"] == "agent_done":
                    m = ev["metrics"]
                    if m.get("model"):
                        console.print(
                            f"\n\n[dim]{m['model']} · {'LoRA ON' if m.get('adapter_active') else 'Base'} · "
                            f"{m.get('decode_tps', 0)} tok/s decode · {m.get('prefill_tps', 0)} tok/s prefill · "
                            f"{m.get('peak_memory_gb', 0)} GB[/dim]"
                        )
                elif ev["type"] == "error":
                    console.print(f"[red]{ev['error']}[/red]")
        else:
            sys_prompt = str(store.get_setting("system_prompt"))
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
            sig = inspect.signature(engine.stream_chat)
            kwargs: dict[str, Any] = {"max_tokens": max_tokens}
            if "use_adapter" in sig.parameters:
                kwargs["use_adapter"] = not base
            for ev in engine.stream_chat(messages, **kwargs):
                if ev["type"] == "token":
                    console.print(ev["text"], end="", highlight=False)
                elif ev["type"] == "done":
                    m = ev["metrics"]
                    console.print(
                        f"\n\n[dim]{m['model']} · {'LoRA ON' if m['adapter_active'] else 'Base'} · "
                        f"{m['decode_tps']} tok/s decode · {m['prefill_tps']} tok/s prefill · {m['peak_memory_gb']} GB[/dim]"
                    )
                elif ev["type"] == "error":
                    console.print(f"[red]{ev['error']}[/red]")
    finally:
        store.close()


# ---------- Mycelium Distributed Silicon Cluster CLI (`morel shard` & `morel cluster`) ----------


def _render_cluster_status(payload: dict[str, Any]) -> None:
    world_size = int(payload.get("world_size") or 1)
    pooled_gb = payload.get("pooled_memory_gb", 0)
    total_ram = payload.get("total_ram_gb", pooled_gb)
    unlocked = payload.get("unlocked_model_class", "8B")
    rec_model = payload.get("recommended_cluster_model") or "—"
    active_model = payload.get("active_model_path") or "none"
    topology = str(payload.get("topology") or "linear").lower()
    sp = payload.get("sandwich_privacy") if isinstance(payload.get("sandwich_privacy"), dict) else {}
    sc = payload.get("spot_check") if isinstance(payload.get("spot_check"), dict) else {}

    topo_line = (
        f"Topology: [bold green]SANDWICH ZERO-TRUST[/bold green] "
        f"(head={sp.get('head_layers', 2)}, tail={sp.get('tail_layers', 2)}, "
        f"0 plaintext exposed, Personal LoRA local only)"
        if topology == "sandwich"
        else "Topology: [bold white]LINEAR LAN[/bold white]"
    )
    spot_line = ""
    if sc:
        rate_pct = round(float(sc.get("rate", 0.02)) * 100, 1)
        spot_line = (
            f"\nSpot-Checks: {rate_pct}% rate · "
            f"{sc.get('total_passed', 0)}/{sc.get('total_run', 0)} passed · "
            f"Quarantined: {sc.get('quarantined_count', len(sc.get('quarantined_peers') or []))}"
        )

    console.print(
        Panel.fit(
            f"[bold cyan]Mycelium Distributed Silicon Cluster[/bold cyan]\n"
            f"{topo_line}\n"
            f"Nodes Online: [bold white]{world_size}[/bold white] · "
            f"Pooled AI Memory: [bold cyan]{pooled_gb} GB[/bold cyan] ({total_ram} GB total RAM)\n"
            f"Unlocked Model Class: [bold yellow]{unlocked}[/bold yellow] · "
            f"Recommended: [cyan]{rec_model}[/cyan]\n"
            f"Active Model: [dim]{active_model}[/dim]{spot_line}",
            border_style="cyan",
        )
    )

    plan = list(payload.get("shard_plan") or payload.get("nodes") or [])
    if plan:
        t = Table(title="Transformer Layer Shard Plan", border_style="bright_black")
        t.add_column("Node", style="cyan")
        t.add_column("Role")
        t.add_column("Status")
        t.add_column("AI Memory", justify="right")
        t.add_column("Layers", justify="right")
        t.add_column("Share", justify="right")
        t.add_column("Latency", justify="right")
        for n in plan:
            is_local = bool(n.get("is_local"))
            st = str(n.get("status") or "ready")
            st_fmt = f"[green]{st}[/green]" if st in {"ready", "online", "loaded", "idle"} else f"[red]{st}[/red]"
            l_start = n.get("layer_start", 0)
            l_end = n.get("layer_end", 0)
            layer_str = f"{l_start}..{l_end}" if l_end else "—"
            share = n.get("share_pct")
            share_str = f"{share:.1f}%" if isinstance(share, (int, float)) else "—"
            lat = n.get("latency_ms")
            lat_str = "local" if is_local else (f"{lat:.1f} ms" if isinstance(lat, (int, float)) else "—")
            t.add_row(
                str(n.get("name") or n.get("hostname") or n.get("node_id") or ""),
                "primary" if is_local else "peer-shard",
                st_fmt,
                f"{n.get('effective_memory_gb', n.get('total_ram_gb', 0))} GB",
                layer_str,
                share_str,
                lat_str,
            )
        console.print(t)

    join_cmd = payload.get("join_command")
    if join_cmd and world_size <= 1:
        console.print(f"[dim]Fuse another Mac/PC on LAN or Tailscale: run `{join_cmd}` on the peer machine.[/dim]")


@app.command()
def shard(
    port: int = typer.Option(7476, "--port", "-p", help="HTTP port for the headless layer-shard worker daemon."),
    token: str = typer.Option("", "--token", "-t", help="Pairing token protecting /internal/shard/* (defaults to vault pairing_token)."),
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host (0.0.0.0 accepts LAN/Tailscale coordinator connections)."),
    node_id: str = typer.Option("", "--node-id", help="Optional explicit node identifier for this shard worker."),
    beacon: bool = typer.Option(True, "--beacon/--no-beacon", help="Broadcast zero-config Ring 1 LAN discovery beacon (never leaks pairing token)."),
    discovery_port: int = typer.Option(7479, "--discovery-port", help="UDP port for Ring 1 LAN shard discovery."),
) -> None:
    """Run a lightweight headless MLX layer-shard worker daemon to pool this machine's RAM into a SoftOS cluster."""
    import socket as _socket

    store = _open_store()
    try:
        vault_token = str(store.get_setting("pairing_token", "") or "")
        home_dir = store.home_dir
    finally:
        store.close()

    resolved_token = token.strip() or vault_token
    hw = profile_hardware()
    adv_host = hw.lan_ip or hw.tailscale_ip or "127.0.0.1"
    resolved_node_id = node_id.strip() or f"shard-{_socket.gethostname().split('.')[0]}-{port}"

    shard_fastapi: Any = None
    try:
        from morel.cluster import MLXShardWorker, create_shard_app

        worker = MLXShardWorker(node_id=resolved_node_id)
        shard_fastapi = create_shard_app(worker=worker, pairing_token=resolved_token)
    except Exception:
        # Fallback to standard SoftOS FastAPI app with explicit shard_token enforcement
        shard_fastapi = create_app(home_dir=home_dir, port=port, shard_token=resolved_token)

    discovery_beacon = None
    beacon_status = "disabled (--no-beacon)"
    if beacon:
        try:
            from morel.discovery import ShardDiscoveryBeacon

            discovery_beacon = ShardDiscoveryBeacon(
                node_id=resolved_node_id,
                hostname=_socket.gethostname(),
                chip=hw.accelerator_name,
                total_ram_gb=hw.total_ram_gb,
                ai_memory_gb=hw.effective_ai_memory_gb,
                shard_port=port,
                advertise_host=adv_host,
                requires_token=bool(resolved_token),
                version=__version__,
                discovery_port=discovery_port,
            )
            if discovery_beacon.start():
                beacon_status = f"active on UDP :{discovery_beacon.bound_port} (zero-token-leak)"
            else:
                beacon_status = f"skipped (UDP :{discovery_port} busy)"
                discovery_beacon = None
        except Exception:
            beacon_status = "unavailable"
            discovery_beacon = None

    console.print(
        Panel.fit(
            f"[bold cyan]SoftOS Ring 1 Silicon Shard Worker Online[/bold cyan]  ·  v{__version__}\n"
            f"Listen:     [bold white]http://{host}:{port}[/bold white]  (LAN: http://{adv_host}:{port})\n"
            f"Hardware:   {hw.accelerator_name} · [bold]{hw.total_ram_gb} GB[/bold] ({hw.effective_ai_memory_gb} GB AI pool)\n"
            f"Discovery:  [green]{beacon_status}[/green]\n"
            f"Token:      [cyan]{resolved_token}[/cyan]\n"
            f"Join from primary: [yellow]softos cluster join http://{adv_host}:{port} --token {resolved_token}[/yellow]",
            border_style="cyan",
        )
    )
    try:
        uvicorn.run(shard_fastapi, host=host, port=port, log_level="warning")
    finally:
        if discovery_beacon is not None:
            discovery_beacon.stop()


@cluster_app.command("status")
def cluster_status(
    port: int = typer.Option(7474, "--port", "-p", help="Local primary daemon port if running."),
    probe: bool = typer.Option(True, "--probe/--no-probe", help="Actively probe registered shard peers."),
) -> None:
    """Inspect pooled memory, unlocked frontier model tier, and active transformer layer shards."""
    try:
        resp = httpx.get(
            f"http://127.0.0.1:{port}/api/cluster",
            params={"probe": "true" if probe else "false"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            _render_cluster_status(resp.json())
            return
    except Exception:
        pass

    store = _open_store()
    try:
        engine = LocalEngine(store)
        c_obj = getattr(engine, "cluster", None)
        if c_obj is None:
            try:
                from morel.cluster import ClusterCoordinator

                c_obj = ClusterCoordinator(store, local_port=port)
            except Exception:
                c_obj = None
        if c_obj is not None and hasattr(c_obj, "status"):
            if hasattr(c_obj, "set_local_port"):
                c_obj.set_local_port(port)
            payload = c_obj.status(probe=probe)
        else:
            payload = _fallback_cluster_status(store, engine, port)
        _render_cluster_status(payload)
    finally:
        store.close()


@cluster_app.command("discover")
def cluster_discover(
    timeout: float = typer.Option(0.9, "--timeout", help="Discovery listen window in seconds."),
    discovery_port: int = typer.Option(7479, "--discovery-port", help="UDP port for Ring 1 LAN shard discovery."),
    json_out: bool = typer.Option(False, "--json", help="Emit raw JSON output."),
) -> None:
    """Auto-discover SoftOS Ring 1 shard workers on your local Wi-Fi or Thunderbolt LAN."""
    import json as _json
    from morel.discovery import discover_lan_shards

    found = discover_lan_shards(timeout_s=timeout, discovery_port=discovery_port)
    if json_out:
        typer.echo(_json.dumps({"discovered": found, "count": len(found)}, indent=2))
        return
    if not found:
        console.print(
            "[yellow]No Ring 1 LAN shards detected.[/yellow] Start a spare machine with [cyan]softos shard --port 7476[/cyan]."
        )
        return

    tbl = Table(title=f"Discovered Ring 1 LAN Shards ({len(found)})")
    tbl.add_column("Node ID", style="cyan")
    tbl.add_column("Silicon", style="white")
    tbl.add_column("RAM (AI Pool)", style="green")
    tbl.add_column("Endpoint", style="yellow")
    tbl.add_column("RTT", style="magenta")
    for item in found:
        tbl.add_row(
            str(item["node_id"]),
            str(item["chip"]),
            f"{item['total_ram_gb']} GB ({item['ai_memory_gb']} GB)",
            str(item["url"]),
            f"{item['rtt_ms']} ms",
        )
    console.print(tbl)
    console.print(
        f"[dim]Join with:[/dim] [cyan]softos cluster join {found[0]['url']} --token <pairing-token>[/cyan]"
    )


@cluster_app.command("join")
def cluster_join(
    peer_url: str = typer.Argument(..., help="Base URL of a peer running `morel shard`, e.g. http://192.168.1.25:7476."),
    token: str = typer.Option("", "--token", "-t", help="Peer pairing token (defaults to local pairing token)."),
    name: str = typer.Option("", "--name", "-n", help="Optional display name for this peer node."),
    port: int = typer.Option(7474, "--port", "-p", help="Local primary daemon port if running."),
) -> None:
    """Fuse a remote or localhost `morel shard` node into your Mycelium Silicon Cluster."""
    clean_url = peer_url.strip().rstrip("/")
    if not clean_url.startswith(("http://", "https://")):
        clean_url = f"http://{clean_url}"

    body: dict[str, Any] = {"base_url": clean_url}
    if token.strip():
        body["token"] = token.strip()
    if name.strip():
        body["name"] = name.strip()

    try:
        resp = httpx.post(f"http://127.0.0.1:{port}/api/cluster/peers", json=body, timeout=8.0)
        if resp.status_code == 200:
            data = resp.json()
            console.print(f"[bold green]Joined cluster peer:[/bold green] {clean_url}")
            if isinstance(data.get("cluster"), dict):
                _render_cluster_status(data["cluster"])
            return
    except Exception:
        pass

    store = _open_store()
    try:
        engine = LocalEngine(store)
        c_obj = getattr(engine, "cluster", None)
        if c_obj is None:
            try:
                from morel.cluster import ClusterCoordinator

                c_obj = ClusterCoordinator(store, local_port=port)
            except Exception:
                c_obj = None
        if c_obj is not None and hasattr(c_obj, "add_peer"):
            res = c_obj.add_peer(clean_url, token=token.strip() or None, name=name.strip() or None)
            cluster_payload = res.get("cluster") if isinstance(res, dict) else None
            if not isinstance(cluster_payload, dict):
                cluster_payload = c_obj.status(probe=False)
        else:
            store.upsert_cluster_peer(clean_url, name=name.strip() or None, token=token.strip())
            cluster_payload = _fallback_cluster_status(store, engine, port)
        console.print(f"[bold green]Registered cluster peer:[/bold green] {clean_url}")
        _render_cluster_status(cluster_payload)
    finally:
        store.close()


@cluster_app.command("remove")
def cluster_remove(
    node_id: str = typer.Argument(..., help="Peer node_id or base_url to remove from the cluster."),
    port: int = typer.Option(7474, "--port", "-p", help="Local primary daemon port if running."),
) -> None:
    """Remove a shard peer from your Mycelium Silicon Cluster and rebalance to remaining silicon."""
    try:
        resp = httpx.delete(f"http://127.0.0.1:{port}/api/cluster/peers/{node_id}", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("ok"):
                console.print(f"[yellow]Removed cluster peer:[/yellow] {node_id}")
            else:
                console.print(f"[red]Cluster peer not found:[/red] {node_id}")
                raise typer.Exit(code=1)
            return
    except typer.Exit:
        raise
    except Exception:
        pass

    store = _open_store()
    try:
        engine = LocalEngine(store)
        c_obj = getattr(engine, "cluster", None)
        if c_obj is None:
            try:
                from morel.cluster import ClusterCoordinator

                c_obj = ClusterCoordinator(store, local_port=port)
            except Exception:
                c_obj = None
        if c_obj is not None and hasattr(c_obj, "remove_peer"):
            ok = bool(c_obj.remove_peer(node_id))
        else:
            ok = store.delete_cluster_peer(node_id)
    finally:
        store.close()

    if ok:
        console.print(f"[yellow]Removed cluster peer:[/yellow] {node_id}")
    else:
        console.print(f"[red]Cluster peer not found:[/red] {node_id}")
        raise typer.Exit(code=1)


@cluster_app.command("topology")
def cluster_topology(
    mode: str = typer.Argument(..., help="Cluster sharding topology: 'sandwich' (zero-trust) or 'linear' (trusted LAN)."),
    head: int = typer.Option(2, "--head", help="Number of early transformer layers pinned locally in sandwich mode."),
    tail: int = typer.Option(2, "--tail", help="Number of final transformer layers pinned locally in sandwich mode."),
    spot_check: float = typer.Option(0.02, "--spot-check", help="Fraction of middle-shard frames randomly spot-checked (0.0-1.0)."),
    port: int = typer.Option(7474, "--port", "-p", help="Local primary daemon port if running."),
) -> None:
    """Switch Mycelium cluster topology between `sandwich` (zero-trust blind middle shards) and `linear`."""
    norm_mode = mode.strip().lower()
    if norm_mode not in {"sandwich", "linear"}:
        console.print(f"[bold red]Invalid topology `{mode}`.[/bold red] Expected `sandwich` or `linear`.")
        raise typer.Exit(code=1)
    if head < 1 or tail < 1:
        console.print("[bold red]--head and --tail must both be >= 1.[/bold red]")
        raise typer.Exit(code=1)
    if not (0.0 <= spot_check <= 1.0):
        console.print("[bold red]--spot-check must be between 0.0 and 1.0.[/bold red]")
        raise typer.Exit(code=1)

    body = {
        "topology": norm_mode,
        "head_layers": head,
        "tail_layers": tail,
        "spot_check_rate": spot_check,
    }
    if not os.environ.get("MOREL_HOME"):
        try:
            resp = httpx.post(f"http://127.0.0.1:{port}/api/cluster/topology", json=body, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                console.print(f"[bold green]Cluster topology set to {norm_mode.upper()}.[/bold green]")
                if isinstance(data.get("cluster"), dict):
                    _render_cluster_status(data["cluster"])
                return
        except Exception:
            pass

    store = _open_store()
    try:
        store.set_setting("cluster_topology", norm_mode)
        store.set_setting("sandwich_head_layers", head)
        store.set_setting("sandwich_tail_layers", tail)
        store.set_setting("spot_check_rate", spot_check)
        engine = LocalEngine(store)
        c_obj = getattr(engine, "cluster", None)
        if c_obj is not None and hasattr(c_obj, "set_topology"):
            try:
                sig = inspect.signature(c_obj.set_topology)
                kw: dict[str, Any] = {}
                if "head_layers" in sig.parameters:
                    kw["head_layers"] = head
                if "tail_layers" in sig.parameters:
                    kw["tail_layers"] = tail
                if "spot_check_rate" in sig.parameters:
                    kw["spot_check_rate"] = spot_check
                if "rebalance" in sig.parameters:
                    kw["rebalance"] = False
                cluster_payload = c_obj.set_topology(norm_mode, **kw)
            except Exception:
                cluster_payload = c_obj.status(probe=False)
        else:
            cluster_payload = _fallback_cluster_status(store, engine, port)
        console.print(f"[bold green]Cluster topology set to {norm_mode.upper()}.[/bold green]")
        _render_cluster_status(cluster_payload)
    finally:
        store.close()


# ---------- Reciprocal Compute Credit Ledger CLI (`morel credit`) ----------


@credit_app.command("status")
def credit_status() -> None:
    """Inspect earned/spent layer-tokens, BitTorrent Tit-for-Tat ratio, spot-checks, and chain integrity."""
    from morel.exchange import ReciprocalExchange

    store = _open_store()
    try:
        exchange = ReciprocalExchange(store)
        summary = exchange.summary()
    finally:
        store.close()

    chain_badge = "[bold green]VERIFIED[/bold green]" if summary["chain_valid"] else "[bold red]TAMPERED[/bold red]"
    pass_rate = summary.get("spot_check_pass_rate")
    pass_rate_str = f"{pass_rate * 100:.1f}%" if isinstance(pass_rate, (int, float)) else "—"
    x402 = summary.get("x402_overflow") or {}

    console.print(
        Panel.fit(
            f"[bold cyan]Reciprocal Compute Credit Ledger[/bold cyan]  ·  Chain: {chain_badge}\n"
            f"Earned: [bold green]{summary['earned_credits']:.4f}[/bold green] cr "
            f"({summary['earned_layer_tokens']:,} layer-tok)  ·  "
            f"Spent: [bold yellow]{summary['spent_credits']:.4f}[/bold yellow] cr "
            f"({summary['spent_layer_tokens']:,} layer-tok)\n"
            f"Slashed: [bold red]{summary['slashed_credits']:.4f}[/bold red] cr  ·  "
            f"Net Balance: [bold white]{summary['net_credits']:.4f}[/bold white] cr  ·  "
            f"Tit-for-Tat Ratio: [bold cyan]{summary['tit_for_tat_ratio']:.4f}[/bold cyan]\n"
            f"Spot-Checks: {summary['spot_checks_passed']}/{summary['spot_checks_total']} passed ({pass_rate_str})  ·  "
            f"Quarantined Peers: {summary['quarantined_peers']}\n"
            f"x402 Overflow: {'ON' if x402.get('enabled') else 'OFF'} "
            f"(${x402.get('rate_usdc_per_1m_layer_tokens', 0.02)} {x402.get('currency', 'USDC')}/1M layer-tok on {x402.get('network', 'base')})",
            border_style="cyan",
        )
    )

    peers = summary.get("peers") or []
    if peers:
        tbl = Table(title="Reciprocal Peer Trust & Accounting", border_style="bright_black")
        tbl.add_column("Peer", style="cyan")
        tbl.add_column("Earned", justify="right")
        tbl.add_column("Spent", justify="right")
        tbl.add_column("Spot-Checks", justify="right")
        tbl.add_column("Trust", justify="right")
        tbl.add_column("Status")
        for p in peers:
            status_str = "[bold red]QUARANTINED[/bold red]" if p["quarantined"] else "[green]trusted[/green]"
            tbl.add_row(
                f"{p['peer_name']} ({p['peer_id']})",
                f"{p['earned_credits']:.4f}",
                f"{p['spent_credits']:.4f}",
                f"{p['spot_checks_passed']} ok / {p['spot_checks_failed']} fail",
                f"{p['trust_score']:.2f}",
                status_str,
            )
        console.print(tbl)


@credit_app.command("verify")
def credit_verify() -> None:
    """Cryptographically replay and verify every HMAC-SHA256 hash-chained row in `credit_ledger`."""
    from morel.exchange import ReciprocalExchange

    store = _open_store()
    try:
        exchange = ReciprocalExchange(store)
        res = exchange.verify_chain()
    finally:
        store.close()

    if res["valid"]:
        console.print(
            f"[bold green]LEDGER CHAIN VERIFIED:[/bold green] "
            f"{res['entries_checked']} hash-chained entries intact (HMAC-SHA256 valid)."
        )
    else:
        console.print(
            f"[bold red]LEDGER INTEGRITY FAILURE:[/bold red] "
            f"Chain broken at entry `{res.get('broken_at_id')}` "
            f"(checked {res.get('entries_checked', 0)} entries): {res.get('error', 'digest mismatch')}"
        )
        raise typer.Exit(code=1)


# ---------- Signed Hive Cartridges CLI (`morel cartridge`) ----------


@cartridge_app.command("pack")
def cartridge_pack(
    adapter_dir: Path = typer.Argument(..., exists=True, help="Path to MLX LoRA adapter directory (`adapters.safetensors` + `adapter_config.json`)."),
    name: str = typer.Option(..., "--name", "-n", help="Human-readable cartridge name."),
    domain: str = typer.Option(..., "--domain", "-d", help="Domain tag (e.g. medicine, rust, finance, coding)."),
    out: Path = typer.Option(..., "--out", "-o", help="Destination `.morel-cartridge.zip` file path."),
    version: str = typer.Option("1.0.0", "--version", "-v", help="Cartridge semantic version."),
    author: str = typer.Option("local", "--author", "-a", help="Author or collective identifier."),
    base_model: str = typer.Option("", "--base-model", help="Optional explicit base model path/repo ID."),
    sign: bool = typer.Option(True, "--sign/--no-sign", help="Sign with local store HMAC-SHA256 key (still includes content SHA-256)."),
) -> None:
    """Pack an MLX LoRA adapter directory into a cryptographically signed `.morel-cartridge.zip`."""
    from morel.cartridges import pack_cartridge

    store = _open_store()
    try:
        signing_key = str(store.get_setting("exchange_signing_secret", "") or "").strip() if sign else None
        resolved_base = base_model.strip() or str(store.get_setting("active_model_path", "") or "")
    finally:
        store.close()

    try:
        res = pack_cartridge(
            adapter_dir,
            out,
            name=name,
            domain=domain,
            version=version,
            author=author,
            base_model=resolved_base,
            signing_key=signing_key or None,
        )
    except Exception as exc:
        console.print(f"[bold red]Cartridge pack failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        Panel.fit(
            f"[bold cyan]Signed Hive Cartridge Packed[/bold cyan]  ·  [bold]{res['name']}[/bold]\n"
            f"ID:        [cyan]{res['id']}[/cyan]  ·  Domain: [yellow]{res['domain']}[/yellow]  ·  v{res['version']}\n"
            f"SHA-256:   [dim]{res['sha256']}[/dim]\n"
            f"Signature: [green]{res['signature_alg']}[/green] ({res['signature'][:16]}...)\n"
            f"Archive:   [white]{res['zip_path']}[/white] ({round(res['size_bytes'] / 1024.0, 1)} KB)",
            border_style="cyan",
        )
    )


@cartridge_app.command("verify")
def cartridge_verify(
    zip_path: Path = typer.Argument(..., exists=True, help="Path to `.morel-cartridge.zip` archive to verify."),
    key: str = typer.Option("", "--key", help="Optional explicit HMAC signing secret to verify against."),
) -> None:
    """Cryptographically verify SHA-256 file digests, manifest integrity, and signature of a cartridge."""
    from morel.cartridges import _peek_manifest_for_local_key, verify_cartridge

    resolved_key: str | None = key.strip() or None
    if resolved_key is None:
        store = _open_store()
        try:
            resolved_key = _peek_manifest_for_local_key(zip_path.expanduser().resolve(), store)
        finally:
            store.close()

    res = verify_cartridge(zip_path, signing_key=resolved_key)
    if res["valid"]:
        mf = res.get("manifest") or {}
        console.print(
            f"[bold green]CARTRIDGE VERIFIED:[/bold green] "
            f"[bold]{mf.get('name')}[/bold] ({mf.get('domain')} · v{mf.get('version')}) · "
            f"SHA-256: [dim]{res['sha256'][:16]}...[/dim] · "
            f"alg={res.get('signature_alg')} (hmac_verified={res.get('hmac_verified', False)})"
        )
    else:
        console.print(f"[bold red]CARTRIDGE VERIFICATION FAILED:[/bold red] {res.get('error')}")
        raise typer.Exit(code=1)


@cartridge_app.command("install")
def cartridge_install(
    zip_path: Path = typer.Argument(..., exists=True, help="Path to a signed `.morel-cartridge.zip` archive."),
    stack: bool = typer.Option(True, "--stack/--no-stack", help="Auto-SVD-stack with your active Personal LoRA adapter without overwriting personal memory."),
    cartridge_scale: float = typer.Option(0.65, "--cartridge-scale", help="Scalar weight α_cartridge when SVD-stacking."),
    personal_scale: float = typer.Option(0.80, "--personal-scale", help="Scalar weight α_personal when SVD-stacking."),
    rank: int = typer.Option(16, "--rank", help="Target LoRA rank for SVD composition."),
) -> None:
    """Verify, install, and optionally auto-SVD-stack a signed Hive Cartridge onto your local brain."""
    from morel.cartridges import install_cartridge

    store = _open_store()
    try:
        engine = LocalEngine(store)
        res = install_cartridge(
            store,
            engine,
            zip_path,
            stack_with_personal=stack,
            cartridge_scale=cartridge_scale,
            personal_scale=personal_scale,
            target_rank=rank,
        )
    except Exception as exc:
        console.print(f"[bold red]Cartridge install rejected:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        store.close()

    crt = res["cartridge"]
    stacked = res.get("stacked_adapter")
    svd = res.get("svd_metrics") or {}
    stack_line = (
        f"SVD Stacked: [bold green]{stacked['name']}[/bold green] "
        f"(energy retained: {svd.get('energy_retained_ratio', 1.0) * 100:.2f}%, "
        f"rel frob err: {svd.get('relative_frobenius_error', 0.0):.6f})"
        if stacked
        else f"Activated directly as: [bold cyan]{(res.get('active_adapter') or {}).get('name', crt['name'])}[/bold cyan]"
    )
    console.print(
        Panel.fit(
            f"[bold green]Installed Verified Hive Cartridge[/bold green]  ·  [bold]{crt['name']}[/bold]\n"
            f"ID:      [cyan]{crt['id']}[/cyan]  ·  Domain: [yellow]{crt['domain']}[/yellow]  ·  v{crt['version']}\n"
            f"SHA-256: [dim]{crt['sha256'][:24]}...[/dim]\n"
            f"{stack_line}",
            border_style="green",
        )
    )


@cartridge_app.command("list")
def cartridge_list() -> None:
    """List installed signed Hive Cartridges and their SVD-stacked adapter status."""
    store = _open_store()
    try:
        cartridges = store.list_cartridges()
        active = store.get_active_adapter()
    finally:
        store.close()

    if not cartridges:
        console.print(
            "[dim]No Hive Cartridges installed yet.[/dim]\n"
            "Install one with: [cyan]morel cartridge install <file.morel-cartridge.zip>[/cyan]"
        )
        return

    tbl = Table(title="Installed Signed Hive Cartridges", border_style="bright_black")
    tbl.add_column("ID", style="cyan")
    tbl.add_column("Name")
    tbl.add_column("Domain", style="yellow")
    tbl.add_column("Version")
    tbl.add_column("SHA-256", style="dim")
    tbl.add_column("Verified")
    tbl.add_column("Stacked Adapter")
    for c in cartridges:
        stk = str(c.get("stacked_adapter_id") or "—")
        if active and stk == active.get("id"):
            stk = f"[bold green]{stk} (active)[/bold green]"
        tbl.add_row(
            str(c["id"]),
            str(c["name"]),
            str(c["domain"]),
            str(c["version"]),
            f"{str(c['sha256'])[:12]}...",
            "[green]VERIFIED[/green]" if c.get("verified") else "[red]NO[/red]",
            stk,
        )
    console.print(tbl)


# ---------- Federated Hive-Dream TIES-LoRA CLI (`morel hive`) ----------


@hive_app.command("merge")
def hive_merge(
    adapter_dirs: list[Path] = typer.Argument(
        ...,
        help="Independent MLX LoRA adapter directories to merge via DP-clipped TIES-LoRA.",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Destination directory for the merged Hive LoRA adapter.",
    ),
    density: float = typer.Option(
        0.7,
        "--density",
        help="Top-k magnitude fraction to keep during TIES Trim (0 < density <= 1.0).",
    ),
    max_norm: float = typer.Option(
        5.0,
        "--max-norm",
        help="DP L2 clipping norm ceiling per contributor delta (<= 0 disables clipping).",
    ),
    dp_noise_std: float = typer.Option(
        0.0,
        "--dp-noise-std",
        help="Optional local Gaussian DP noise std added per contributor delta.",
    ),
    hive_name: str = typer.Option(
        "hive-merged",
        "--name",
        help="Identifier written to adapter_config.json and hive_manifest.json.",
    ),
    weights: str = typer.Option(
        "",
        "--weights",
        help="Optional comma-separated positive contributor weights matching adapter count.",
    ),
    rank: int | None = typer.Option(
        None,
        "--rank",
        help="Optional output LoRA rank (defaults to input adapter rank).",
    ),
) -> None:
    """Merge N independent LoRA adapters via DP-clipped TIES-Merging (zero raw data shared)."""
    from morel.hive import ties_merge_adapters

    parsed_weights: list[float] | None = None
    if weights.strip():
        try:
            parsed_weights = [float(part.strip()) for part in weights.split(",") if part.strip()]
        except ValueError as exc:
            console.print(f"[bold red]Invalid --weights value:[/bold red] {weights}")
            raise typer.Exit(code=1) from exc

    clip_bound: float | None = float(max_norm) if max_norm > 0.0 else None

    try:
        manifest = ties_merge_adapters(
            adapter_paths=list(adapter_dirs),
            output_dir=out,
            weights=parsed_weights,
            density=density,
            max_l2_norm=clip_bound,
            dp_noise_std=dp_noise_std,
            hive_name=hive_name,
            target_rank=rank,
        )
    except Exception as exc:
        console.print(f"[bold red]Hive merge failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    metrics = manifest["metrics"]
    console.print(
        Panel.fit(
            f"[bold cyan]Federated Hive-Dream TIES-LoRA Merge Complete[/bold cyan]  ·  [bold]{hive_name}[/bold]\n"
            f"Contributors:   [bold]{manifest['contributors_count']}[/bold] adapters  ·  "
            f"Density: [yellow]{density:.2f}[/yellow]  ·  "
            f"DP Clip: [green]{f'L2 <= {clip_bound:.2f}' if clip_bound is not None else 'disabled'}[/green]\n"
            f"Sign Agreement: [bold green]{metrics['mean_agreement_ratio'] * 100:.1f}%[/bold green]  ·  "
            f"Sparsity: [cyan]{metrics['mean_sparsity'] * 100:.1f}%[/cyan]  ·  "
            f"SVD Rel Error: [yellow]{metrics['relative_frobenius_error']:.4f}[/yellow]\n"
            f"Output:         [white]{manifest['output_dir']}[/white]\n"
            f"SHA-256:        [dim]{manifest['sha256'][:16]}...[/dim]  "
            f"([dim]{metrics['elapsed_seconds']:.2f}s[/dim])",
            border_style="cyan",
        )
    )

    tbl = Table(title="Contributor DP L2 Clipping Ledger", border_style="bright_black")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Adapter", style="cyan")
    tbl.add_column("Weight", justify="right")
    tbl.add_column("Pre-Clip L2", justify="right")
    tbl.add_column("Post-Clip L2", justify="right")
    tbl.add_column("Clipped")
    for c in manifest["contributors"]:
        tbl.add_row(
            str(c["index"] + 1),
            Path(c["adapter_dir"]).name,
            f"{c['normalized_weight']:.3f}",
            f"{c['pre_clip_l2_norm']:.4f}",
            f"{c['post_clip_l2_norm']:.4f}",
            "[yellow]YES[/yellow]" if c["clipped"] else "[green]NO[/green]",
        )
    console.print(tbl)


@hive_app.command("stack")
def hive_stack(
    hive: Path = typer.Option(
        ...,
        "--hive",
        help="Shared Hive LoRA adapter directory (ΔW_hive).",
    ),
    personal: Path = typer.Option(
        ...,
        "--personal",
        help="Private Personal LoRA adapter directory (ΔW_personal).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Destination directory for the composed W_base + ΔW_hive + ΔW_personal LoRA adapter.",
    ),
    hive_scale: float = typer.Option(
        0.6,
        "--hive-scale",
        help="Scalar weight α_hive on ΔW_hive.",
    ),
    personal_scale: float = typer.Option(
        0.8,
        "--personal-scale",
        help="Scalar weight α_personal on ΔW_personal.",
    ),
    rank: int | None = typer.Option(
        None,
        "--rank",
        help="Optional output LoRA rank (defaults to max(r_hive, r_personal); set r_hive+r_personal for lossless stack).",
    ),
) -> None:
    """Compose ΔW_hive + ΔW_personal into one drop-in MLX LoRA adapter via exact low-rank SVD."""
    from morel.hive import stack_hive_and_personal

    try:
        manifest = stack_hive_and_personal(
            hive_adapter_dir=hive,
            personal_adapter_dir=personal,
            output_dir=out,
            hive_scale=hive_scale,
            personal_scale=personal_scale,
            target_rank=rank,
        )
    except Exception as exc:
        console.print(f"[bold red]Hive stack failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    metrics = manifest["metrics"]
    console.print(
        Panel.fit(
            f"[bold cyan]Hive + Personal SVD LoRA Composition Complete[/bold cyan]\n"
            f"Formula:        [white]W_base + {hive_scale:.2f}·ΔW_hive + {personal_scale:.2f}·ΔW_personal[/white]\n"
            f"Rank:           [bold]{manifest['target_rank']}[/bold] "
            f"(hive r={manifest['hive_rank']} + personal r={manifest['personal_rank']}, "
            f"{'[green]LOSSLESS[/green]' if metrics['lossless'] else '[yellow]SVD OPTIMAL[/yellow]'})\n"
            f"Frobenius Err:  [bold yellow]{metrics['frobenius_reconstruction_error']:.6f}[/bold yellow] "
            f"(rel: [cyan]{metrics['relative_frobenius_error']:.6f}[/cyan] · "
            f"energy: [green]{metrics['energy_retained_ratio'] * 100:.2f}%[/green])\n"
            f"Output:         [white]{manifest['output_dir']}[/white]\n"
            f"SHA-256:        [dim]{manifest['sha256'][:16]}...[/dim]  "
            f"([dim]{metrics['elapsed_seconds']:.2f}s[/dim])",
            border_style="cyan",
        )
    )


@app.command()
def airgap(state: str = typer.Argument(..., help="'on' or 'off'")) -> None:
    """Toggle verifiable Air-Gap Mode (blocks all outbound app, MCP, and model-pull calls)."""
    val = state.strip().lower() in {"on", "true", "1", "yes"}
    store = _open_store()
    store.set_setting("air_gapped", val)
    store.close()
    console.print(
        f"Air-Gap Mode: [{'bold green' if val else 'bold yellow'}]"
        f"{'LOCKED (ZERO EGRESS)' if val else 'OPEN (CLOUD APPS & MODEL PULLS PERMITTED)'}[/]"
    )


@app.command()
def service(action: str = typer.Argument(..., help="'install' or 'uninstall' always-on 24/7 background daemon")) -> None:
    """Install or remove Morel as an always-on 24/7 local OS service (macOS launchd / Linux systemd)."""
    sys_name = platform.system()
    python_bin = sys.executable

    if sys_name == "Darwin":
        plist_path = Path.home() / "Library" / "LaunchAgents" / "ai.morel.daemon.plist"
        if action == "install":
            plist_path.parent.mkdir(parents=True, exist_ok=True)
            log_dir = Path.home() / ".morel" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            plist_path.write_text(
                f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>ai.morel.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_bin}</string>
        <string>-m</string>
        <string>morel.cli</string>
        <string>up</string>
        <string>--port</string>
        <string>7474</string>
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key><string>{log_dir / 'morel.out.log'}</string>
    <key>StandardErrorPath</key><string>{log_dir / 'morel.err.log'}</string>
</dict>
</plist>
""",
                encoding="utf-8",
            )
            subprocess.run(["launchctl", "load", "-w", str(plist_path)], check=False)
            console.print(f"[green]Installed always-on macOS LaunchAgent:[/green] {plist_path}")
        elif action == "uninstall":
            if plist_path.exists():
                subprocess.run(["launchctl", "unload", "-w", str(plist_path)], check=False)
                plist_path.unlink()
            console.print("[yellow]Removed macOS LaunchAgent.[/yellow]")
    elif sys_name == "Linux":
        unit_path = Path.home() / ".config" / "systemd" / "user" / "morel.service"
        if action == "install":
            unit_path.parent.mkdir(parents=True, exist_ok=True)
            unit_path.write_text(
                f"""[Unit]
Description=Morel Personal AI Appliance Daemon
After=network.target

[Service]
ExecStart={python_bin} -m morel.cli up --port 7474
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
""",
                encoding="utf-8",
            )
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
            subprocess.run(["systemctl", "--user", "enable", "--now", "morel.service"], check=False)
            console.print(f"[green]Installed Linux systemd user service:[/green] {unit_path}")
        elif action == "uninstall":
            subprocess.run(["systemctl", "--user", "disable", "--now", "morel.service"], check=False)
            if unit_path.exists():
                unit_path.unlink()
            console.print("[yellow]Removed Linux systemd service.[/yellow]")
    else:
        console.print(f"[yellow]Run `morel up` on startup via Task Scheduler on {sys_name}.[/yellow]")


@shield_app.command("redact")
def shield_redact(
    prompt: str = typer.Argument(..., help="Prompt text to compile into a zero-leak Ring 2 abstraction."),
    entity: list[str] = typer.Option([], "--entity", "-e", help="Extra private vault term(s) to abstract."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Compile a sensitive prompt on Ring 1 into a zero-leak entity-abstracted Ring 2 payload."""
    import json as _json
    from morel.shield import SemanticPrivacyCompiler

    compiler = SemanticPrivacyCompiler(vault_entities=entity)
    session = compiler.compile(prompt)
    payload = {
        "compiled_text": session.compiled_text,
        "summary": session.summary(),
    }
    if json_out:
        typer.echo(_json.dumps(payload, indent=2))
        return
    console.print(
        Panel(
            f"[bold green]Zero-Leak Verified:[/bold green] {session.zero_leak_verified}\n"
            f"[bold cyan]Ring 2 Wire Prompt:[/bold cyan]\n{session.compiled_text}\n\n"
            f"[dim]Redacted {session.summary()['redacted_count']} item(s) "
            f"({session.summary()['one_way_secret_count']} one-way secret(s), "
            f"{session.summary()['reversible_entity_count']} reversible entity(ies)) "
            f"in {session.summary()['compile_ms']} ms[/dim]",
            title="SoftOS Ring 2 Semantic Privacy Shield",
            border_style="green",
        )
    )


@shield_app.command("verify-tee")
def shield_verify_tee(
    quote_file: Path = typer.Argument(..., help="Path to signed Ring 2-CC hardware attestation quote JSON."),
    nonce: str = typer.Option(..., "--nonce", help="Expected client challenge nonce."),
    allow_measurement: list[str] = typer.Option(..., "--allow-measurement", help="Allowlisted SHA-384 measurement(s)."),
    trust_secret: str = typer.Option(..., "--trust-secret", help="HMAC-SHA384 trust root secret for verification."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Verify a Ring 2-CC hardware TEE attestation quote (H100/B200 CC, SEV-SNP, TDX)."""
    import json as _json
    from morel.shield import TEEAttestationVerifier

    quote = _json.loads(quote_file.read_text(encoding="utf-8"))
    verifier = TEEAttestationVerifier(
        allowed_measurements=allow_measurement,
        trust_root_secret=trust_secret,
    )
    res = verifier.verify_quote(quote, expected_nonce=nonce)
    if json_out:
        typer.echo(_json.dumps(res.to_dict(), indent=2))
    else:
        status_label = "[bold green]VERIFIED[/bold green]" if res.valid else "[bold red]REJECTED[/bold red]"
        console.print(f"{status_label} · platform={res.platform} · reason={res.reason}")
    if not res.valid:
        raise typer.Exit(code=1)


@coop_app.command("status")
def coop_status(
    block_size: int = typer.Option(64, "--block-size", help="2D DCT chunk size (default 64x64=4096)."),
    top_k: int = typer.Option(4, "--top-k", help="Top-k DCT frequency coefficients kept per chunk."),
) -> None:
    """Inspect Ring 3 Nous-style DeMo (2D-DCT Top-k) readiness, etiquette gate, and compression factor."""
    from morel.demo_coop import check_mesh_etiquette

    profile = profile_hardware()
    etq = check_mesh_etiquette(
        on_ac_power=profile.on_ac_power,
        cpu_percent=profile.cpu_percent,
        memory_percent=profile.memory_percent,
        idle_seconds=profile.idle_seconds,
    )
    area = block_size * block_size
    theo_fp32_x = round((area * 4) / max(1, top_k * 4), 1)
    theo_bf16_x = round((area * 2) / max(1, top_k * 4), 1)
    gate_text = "[green]READY[/green]" if etq.allowed else f"[yellow]PAUSED ({', '.join(etq.reasons)})[/yellow]"
    console.print(
        Panel(
            f"[bold cyan]Ring 3 Cooperative DeMo (2D-DCT Top-k)[/bold cyan]\n"
            f"Hardware: {profile.cpu_brand} ({profile.total_ram_gb:.1f} GB unified · AC={profile.on_ac_power})\n"
            f"Etiquette Gate: {gate_text} (CPU {profile.cpu_percent:.0f}% · RAM {profile.memory_percent:.0f}%)\n"
            f"DCT Chunk: {block_size}x{block_size} ({area} coeffs) · Top-k: {top_k}\n"
            f"Raw Payload Compression: ~{theo_fp32_x}x vs FP32 (~{theo_bf16_x}x vs BF16)\n"
            f"Guardrails: AC power required · Witness loss verification · Reciprocal Sleep-Credit settlement",
            title="SoftOS Ring 3 Cooperative Training",
            border_style="cyan",
        )
    )


@coop_app.command("bench")
def coop_bench(
    layers: int = typer.Option(12, "--layers", help="Number of rank-16 LoRA projection pairs to benchmark."),
    block_size: int = typer.Option(64, "--block-size", help="2D DCT block size."),
    top_k: int = typer.Option(4, "--top-k", help="Top-k frequency coefficients retained per block."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run a live bare-metal Apple Silicon MLX 2D-DCT DeMo compression benchmark on this machine."""
    import json as _json
    import time as _time
    import mlx.core as mx
    import numpy as np
    from morel.demo_coop import (
        DeMoMLXOptimizer,
        chunk_to_2d_blocks,
        dct2d_mlx,
        idct2d_mlx,
        pack_demo_packet,
        unchunk_from_2d_blocks,
    )

    rng = np.random.default_rng(7)
    grads = {
        f"layers.{i}.self_attn.q_proj.lora_a": mx.array(rng.standard_normal((2048, 16)).astype(np.float32))
        for i in range(layers)
    }
    sample = next(iter(grads.values()))
    b_in, sh, numel = chunk_to_2d_blocks(sample, block_size=block_size)
    recon = unchunk_from_2d_blocks(idct2d_mlx(dct2d_mlx(b_in, block_size), block_size), sh, numel)
    mx.eval(recon)
    dct_err = float(mx.max(mx.abs(sample - recon)).item())

    opt = DeMoMLXOptimizer(peer_id="local-bench", block_size=block_size, top_k=top_k)
    t0 = _time.perf_counter()
    pkt = opt.extract_packet(grads, local_loss=1.5, tokens_processed=512)
    frame = pack_demo_packet(pkt, compress=True)
    elapsed_ms = (_time.perf_counter() - t0) * 1000.0

    result = {
        "layers": layers,
        "block_size": block_size,
        "top_k": top_k,
        "dct_max_err": round(dct_err, 8),
        "raw_fp32_bytes": pkt.raw_fp32_bytes,
        "raw_bf16_bytes": pkt.raw_bf16_bytes,
        "wire_bytes": len(frame),
        "compression_fp32_x": round(pkt.raw_fp32_bytes / max(1, len(frame)), 2),
        "compression_bf16_x": round(pkt.raw_bf16_bytes / max(1, len(frame)), 2),
        "elapsed_ms": round(elapsed_ms, 2),
    }
    if json_out:
        typer.echo(_json.dumps(result, indent=2))
        return
    console.print(
        Panel(
            f"[bold green]Measured Wire Compression:[/bold green] {result['compression_fp32_x']}x vs FP32 ({result['compression_bf16_x']}x vs BF16)\n"
            f"Payload: {result['raw_fp32_bytes']:,} B -> {result['wire_bytes']:,} B in {result['elapsed_ms']} ms\n"
            f"2D-DCT IEEE-754 Round-Trip Max Error: {result['dct_max_err']}",
            title="SoftOS Ring 3 DeMo Bare-Metal Benchmark",
            border_style="green",
        )
    )


# ---------- Ring 1 P2P Encrypted Flashdrive & 1-Command LAN Pairing CLI ----------


@flashdrive_app.command("status")
def flashdrive_status(
    json_out: bool = typer.Option(False, "--json", help="Emit JSON status."),
) -> None:
    """Show local P2P Flashdrive identity, encrypted counts, and paired laptops."""
    import json as _json
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        st = fd.status()
        if json_out:
            typer.echo(_json.dumps(st, indent=2))
            return
        c = st["counts"]
        ident = st["identity"]
        console.print(
            Panel(
                f"[bold cyan]Pod ID:[/bold cyan] {ident['pod_id']}  ·  [bold]Device:[/bold] {ident['device_name']} ({ident['device_id']})\n"
                f"[bold]Crypto:[/bold] {st['encryption']}  ·  [bold]Trusted Peers:[/bold] {c['trusted_peers']}\n"
                f"[bold]Synced:[/bold] {c['threads']} threads · {c['turns']} turns · {c['facts']} facts · "
                f"{c['tombstones']} tombstones · {c['blobs']} encrypted blobs ({st['encrypted_blob_bytes']:,} B)\n"
                f"[dim]Store: {st['flashdrive_dir']}[/dim]",
                title="SoftOS Ring 1 P2P Encrypted Flashdrive",
                border_style="cyan",
            )
        )
        if st["trusted_peers"]:
            t = Table(title="Paired Ring 1 Laptops", border_style="bright_black")
            t.add_column("Device", style="cyan")
            t.add_column("Device ID")
            t.add_column("Peer URL")
            t.add_column("Silicon")
            for p in st["trusted_peers"]:
                t.add_row(
                    str(p.get("device_name") or ""),
                    str(p.get("device_id") or ""),
                    str(p.get("peer_url") or ""),
                    f"{p.get('chip') or '-'} ({p.get('total_ram_gb') or 0:.0f} GB)",
                )
            console.print(t)
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("ingest")
def flashdrive_ingest(
    limit: int = typer.Option(25, "--limit", help="Max recent threads per platform (Antigravity, Codex, Claude)."),
) -> None:
    """Ingest local Antigravity, Codex, and Claude threads into the encrypted P2P Flashdrive."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        res = fd.ingest_local_agent_threads(limit_per_platform=limit)
        console.print(
            f"[bold green]Ingested into P2P Flashdrive[/bold green]: "
            f"Antigravity={res['antigravity']} · Codex={res['codex']} · Claude={res['claude']} · "
            f"Turns={res['turns']} · Unchanged skipped={res['skipped_unchanged']}"
        )
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("put")
def flashdrive_put(
    file_path: Path = typer.Argument(..., exists=True, readable=True, help="Local file to encrypt & add to Flashdrive."),
    kind: str = typer.Option("file", "--kind", help="Artifact kind (file, adapter, transcript, media)."),
) -> None:
    """Encrypt and store a file into the P2P Flashdrive for automatic sync to paired laptops."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        meta = fd.put_blob(file_path.name, file_path.read_bytes(), kind=kind)
        console.print(
            f"[bold green]Encrypted & stored[/bold green] `{meta['name']}` -> "
            f"[cyan]{meta['blob_id']}[/cyan] ({meta['size_bytes']:,} B, SHA-256 {meta['plaintext_sha256'][:16]}...)"
        )
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("get")
def flashdrive_get(
    blob_id: str = typer.Argument(..., help="Blob ID from `softos flashdrive status`."),
    dest: Path = typer.Argument(..., help="Destination output path."),
) -> None:
    """Decrypt and extract a verified file from the P2P Flashdrive."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        meta, data = fd.get_blob(blob_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        console.print(
            f"[bold green]Decrypted & verified[/bold green] `{meta['name']}` ({len(data):,} B) -> {dest}"
        )
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("sync")
def flashdrive_sync(
    peer_url: str | None = typer.Argument(None, help="Optional specific paired peer URL (defaults to all paired peers)."),
) -> None:
    """Run bidirectional Ed25519 + AES-256-GCM P2P sync with paired laptops over LAN/Tailscale."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        targets = [peer_url] if peer_url else [
            str(p["peer_url"]) for p in fd.list_trusted_peers() if str(p.get("peer_url") or "").strip()
        ]
        if not targets:
            console.print("[yellow]No paired peer URLs found yet.[/yellow] Run `softos pod pair` to add another laptop.")
            return
        for url in targets:
            res = fd.sync_with_peer(url)
            console.print(
                f"[bold green]Synced[/bold green] {url} · pulled {res['pulled_ops']} ops / {res['pulled_blobs']} blobs · "
                f"pushed {res['pushed_ops']} ops / {res['pushed_blobs']} blobs · merkle={res['local_merkle_digest']}"
            )
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("export-drop")
def flashdrive_export_drop(
    dest: Path = typer.Argument(..., help="Destination path for zero-knowledge ciphertext drop pack (.softos-drop.json)."),
) -> None:
    """Export an encrypted blind dead-drop pack (zero plaintext) for offline R2/S3/USB sync."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        res = fd.export_blind_drop(dest)
        console.print(
            f"[bold green]Exported zero-knowledge ciphertext drop[/bold green] -> {res['path']} "
            f"({res['bytes']:,} B, {res['ops_exported']} ops, {res['blobs_exported']} blobs, plaintext=False)"
        )
    finally:
        fd.close()
        store.close()


@flashdrive_app.command("import-drop")
def flashdrive_import_drop(
    src: Path = typer.Argument(..., exists=True, readable=True, help="Path to encrypted .softos-drop.json pack."),
) -> None:
    """Import and cryptographically verify an encrypted blind dead-drop pack from another paired laptop."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        res = fd.import_blind_drop(src)
        console.print(
            f"[bold green]Imported blind drop[/bold green]: accepted={res['accepted_ops']} ops / "
            f"{res['accepted_blobs']} blobs · rejected={res['rejected_ops']} · merkle={res['merkle_digest']}"
        )
    finally:
        fd.close()
        store.close()


@pod_app.command("pair")
def pod_pair(
    port: int = typer.Option(7474, "--port", help="Local SoftOS HTTP port listening on LAN."),
    ttl: int = typer.Option(900, "--ttl", help="One-time pairing invite lifetime in seconds."),
    serve: bool = typer.Option(
        False,
        "--serve",
        help="Start the LAN SoftOS server immediately if not already running on --port.",
    ),
) -> None:
    """Generate a 1-command zero-cloud LAN pairing link for your other laptop."""
    hw = profile_hardware()
    lan_ip = hw.lan_ip or "127.0.0.1"
    base_url = f"http://127.0.0.1:{port}"
    lan_url = f"http://{lan_ip}:{port}"

    if not serve:
        try:
            r = httpx.post(
                f"{base_url}/api/pod/pair/create",
                json={"host_url": lan_url, "ttl_seconds": ttl, "enable_lan": True},
                timeout=5.0,
            )
            r.raise_for_status()
            inv = r.json()
            console.print(
                Panel(
                    f"[bold cyan]Run this ONE command on your other laptop (same Wi-Fi / Tailscale):[/bold cyan]\n\n"
                    f"[bold green]{inv['bootstrap_cmd']}[/bold green]\n\n"
                    f"Pair Code: [bold yellow]{inv['pair_code']}[/bold yellow]  ·  "
                    f"Pod ID: [cyan]{inv['pod_id']}[/cyan]  ·  "
                    f"Expires in {inv['expires_in_seconds']}s (single-use)\n"
                    f"[dim]Transfers SoftOS over local LAN, exchanges Ed25519 keys + AES-256-GCM pod key, "
                    f"pairs Ring 1 GPU Shard + P2P Flashdrive, and runs initial thread sync.[/dim]",
                    title="SoftOS Ring 1 Laptop Pairing",
                    border_style="cyan",
                )
            )
            return
        except Exception:
            console.print(
                f"[yellow]No SoftOS server listening on port {port} yet.[/yellow] "
                f"Starting one now (`--serve`) so your other laptop can pair immediately..."
            )

    # Start LAN server in-process with an already-created live invite!
    store = _open_store()
    store.set_setting("remote_access_enabled", True)
    store.close()
    fastapi_app = create_app(port=port)
    inv = fastapi_app.state.pairing.create_invite(host_url=lan_url, ttl_seconds=ttl)
    console.print(
        Panel(
            f"[bold cyan]SoftOS LAN Pairing Server LIVE on {lan_url}[/bold cyan]\n\n"
            f"Paste this ONE command into Terminal on your other laptop:\n\n"
            f"[bold green]{inv['bootstrap_cmd']}[/bold green]\n\n"
            f"Pair Code: [bold yellow]{inv['pair_code']}[/bold yellow]  ·  "
            f"Pod ID: [cyan]{fastapi_app.state.flashdrive.identity.pod_id}[/cyan]  ·  "
            f"Single-use ({inv['expires_in_seconds']}s TTL)",
            title="SoftOS Ring 1 Live Pairing Host",
            border_style="green",
        )
    )
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port, log_level="warning")


@eval_app.command("run")
def eval_run(
    json_out: bool = typer.Option(False, "--json", help="Emit JSON metrics."),
) -> None:
    """Run SoftOS's reproducible supersession, citation, and deletion-lineage evaluation."""
    import json as _json
    from morel.eval_harness import PersonalEvalHarness

    store = _open_store()
    harness = PersonalEvalHarness(store.home_dir)
    try:
        res = harness.run_lineage_audit_eval()
        if json_out:
            typer.echo(_json.dumps(res, indent=2))
            return
        m = res["metrics"]
        console.print(
            Panel(
                f"[bold green]Eval Run {res['id']}[/bold green] ({res['duration_ms']} ms)\n"
                f"Supersession Accuracy: [bold]{m['supersession_accuracy'] * 100:.1f}%[/bold] "
                f"({m['stress_cases']} stress scenarios · stale leak rate {m['stale_fact_leak_rate'] * 100:.1f}%)\n"
                f"Deletion Lineage Audit: [bold]{m['deletion_lineage_accuracy'] * 100:.1f}%[/bold] "
                f"· Context Reduction: [bold]{m['context_reduction_ratio']}x[/bold]\n"
                f"Live User Active Facts: {m['user_active_facts']}",
                title="SoftOS Personal Eval Harness",
                border_style="green",
            )
        )
    finally:
        harness.close()
        store.close()


@flashdrive_app.command("sync-drop-dir")
def flashdrive_sync_drop_dir(
    drop_dir: Path = typer.Argument(..., help="Folder path (iCloud Drive, R2/S3 mount, USB) for zero-knowledge blind drop."),
) -> None:
    """Two-way sync encrypted AES-256-GCM ciphertext packs through an offline folder or R2 mount."""
    from morel.flashdrive import FlashdriveStore

    store = _open_store()
    fd = FlashdriveStore(store.home_dir)
    try:
        res = fd.sync_blind_drop_dir(drop_dir)
        console.print(
            f"[bold green]Zero-Knowledge Blind Drop Synced[/bold green] -> {res['drop_dir']}\n"
            f"  Peer packs checked: {res['peer_packs_checked']} · accepted={res['accepted_ops']} ops / {res['accepted_blobs']} blobs\n"
            f"  Exported ciphertext: {res['exported_ops']} ops / {res['exported_blobs']} blobs (plaintext=False)"
        )
    finally:
        fd.close()
        store.close()


if __name__ == "__main__":
    app()
