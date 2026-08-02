"""Command-line interface.

Everything RETRACK does is reachable from here, without the GUI. That is
deliberate: it makes the program scriptable, testable in CI, and usable over
SSH on a machine with no display.

Run ``retrack --help`` for the command list, or ``retrack doctor`` first to
see what this machine can do.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import typer
except ModuleNotFoundError:  # pragma: no cover
    print(
        "RETRACK's CLI needs Typer.\n  Install with: pip install typer rich",
        file=sys.stderr,
    )
    raise SystemExit(2) from None

from retrack.logging_setup import setup_logging
from retrack.version import APP_NAME, APP_TAGLINE, __version__

app = typer.Typer(
    name="retrack",
    help=f"{APP_NAME} — {APP_TAGLINE}",
    add_completion=True,
    no_args_is_help=True,
)
library_app = typer.Typer(help="Manage the reference library used for authorship checks.")
plugins_app = typer.Typer(help="Scan and inspect audio plugins.")
app.add_typer(library_app, name="library")
app.add_typer(plugins_app, name="plugins")


def _console():
    from rich.console import Console

    return Console()


def _safe(text: object) -> str:
    """Escape Rich markup in dynamic text.

    Rich treats ``[...]`` as style markup, which silently eats the most
    important part of several messages here — ``pip install -e ".[gui]"``
    renders as ``pip install -e "."``, i.e. instructions that do not work.
    Every string that comes from data rather than from a literal in this file
    goes through here.
    """
    from rich.markup import escape

    return escape(str(text))


def _print_lines(lines: list[str]) -> None:
    console = _console()
    for line in lines:
        console.print(_safe(line), highlight=False)


def _progress_bar(description: str):
    """A Rich progress bar plus a callback shaped for the analysis pipeline."""
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=32),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        transient=False,
    )
    task = progress.add_task(description, total=1.0)

    def callback(stage: str, fraction: float) -> None:
        progress.update(task, completed=min(fraction, 1.0), description=f"{description} — {stage}")

    return progress, callback


# ---------------------------------------------------------------------------
# Global options
# ---------------------------------------------------------------------------


@app.callback()
def main_callback(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Errors only."),
) -> None:
    level = "DEBUG" if verbose else ("ERROR" if quiet else "INFO")
    setup_logging(level, quiet_console=quiet)


@app.command()
def version() -> None:
    """Show the version and the license summary."""
    console = _console()
    console.print(f"[bold]{APP_NAME}[/bold] {__version__}")
    console.print(APP_TAGLINE)
    console.print("\nMIT licensed. Optional components have their own licenses — see NOTICE.md.")
    console.print("No paid APIs, no telemetry, no network at analysis time.")


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------


@app.command()
def doctor(
    licenses: bool = typer.Option(False, "--licenses", help="Show the license of every component."),
    refresh: bool = typer.Option(False, "--refresh", help="Re-probe the hardware."),
) -> None:
    """Check this machine: hardware, dependencies and the chosen models."""
    from retrack.system.deps import probe_capabilities
    from retrack.system.hardware import probe_hardware
    from retrack.system.model_selector import plan_models

    console = _console()

    console.rule("[bold]Hardware")
    hardware = probe_hardware(refresh=refresh)
    _print_lines(hardware.summary_lines())
    if hardware.notes:
        console.print()
        for note in hardware.notes:
            console.print(f"  [yellow]•[/yellow] {_safe(note)}")

    console.rule("[bold]Capabilities")
    report = probe_capabilities()
    for capability in report.capabilities:
        mark = "[green]OK  [/green]" if capability.available else "[red]--  [/red]"
        version_text = f" [dim]{_safe(capability.version)}[/dim]" if capability.version else ""
        console.print(f"{mark}{_safe(capability.label)}{version_text}")
        if licenses:
            console.print(f"      [dim]license: {_safe(capability.license)}[/dim]")
        if not capability.available:
            console.print(f"      [dim]enables : {_safe(capability.what_it_enables)}[/dim]")
            console.print(f"      [dim]fallback: {_safe(capability.fallback)}[/dim]")
            console.print(f"      [cyan]install : {_safe(capability.install_hint)}[/cyan]")

    missing = report.missing_required
    if missing:
        console.print(
            f"\n[red]Missing required components: "
            f"{_safe(', '.join(c.label for c in missing))}[/red]"
        )

    console.rule("[bold]Model plan")
    plan = plan_models(hardware)
    _print_lines(plan.summary_lines())
    for warning in plan.warnings:
        console.print(f"  [yellow]![/yellow] {_safe(warning)}")


@app.command()
def models(
    task: str = typer.Option("", help="Show the full catalog for one task."),
    speed: bool = typer.Option(False, "--speed", help="Optimise for speed over quality."),
) -> None:
    """Show which free models RETRACK will use, and the alternatives."""
    from retrack.system.model_selector import catalog_for_task, plan_models

    console = _console()
    if task:
        from rich.table import Table

        table = Table(title=f"Available models — {task}")
        for column in ("Model", "License", "VRAM", "RAM", "Download", "Quality", "Notes"):
            table.add_column(column, overflow="fold")
        for candidate in catalog_for_task(task):
            table.add_row(
                candidate.label, candidate.license,
                f"{candidate.vram_gb:.1f} GB" if candidate.vram_gb else "—",
                f"{candidate.ram_gb:.1f} GB",
                f"{candidate.download_gb:.1f} GB" if candidate.download_gb else "built-in",
                str(candidate.quality), candidate.notes,
            )
        console.print(table)
        return

    plan = plan_models(prefer_speed=speed)
    _print_lines(plan.summary_lines())
    for warning in plan.warnings:
        console.print(f"[yellow]![/yellow] {warning}")


@app.command()
def hardware(
    json_out: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Check DJ controller and audio-interface compatibility."""
    from retrack.hardware import check_compatibility

    report = check_compatibility()
    if json_out:
        import json

        typer.echo(json.dumps(report.to_dict(), indent=2))
        return
    _print_lines(report.summary_lines())


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    audio: Path = typer.Argument(..., exists=True, help="Audio file to analyse."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force a fresh analysis."),
    stems: bool = typer.Option(False, "--stems", help="Write the separated stems to disk."),
    skip: str = typer.Option("", help="Comma-separated stages to skip."),
    json_out: Path | None = typer.Option(None, "--json", help="Write the analysis as JSON."),
) -> None:
    """Analyse a track and print what was found."""
    from retrack.analysis import analyze_file

    progress, callback = _progress_bar("Analysing")
    with progress:
        analysis = analyze_file(
            audio,
            progress=callback,
            use_cache=not no_cache,
            write_stems=stems,
            skip=tuple(s.strip() for s in skip.split(",") if s.strip()),
        )

    _console().print()
    _print_lines(analysis.summary_lines())

    if json_out:
        import json

        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _console().print(f"\n[green]wrote[/green] {json_out}")


@app.command()
def report(
    audio: Path = typer.Argument(..., exists=True),
    out: Path = typer.Option(Path("reports"), "--out", "-o", help="Output directory."),
    formats: str = typer.Option("html,pdf,markdown,json", help="Comma-separated formats."),
    language: str = typer.Option("pt_BR", "--lang", help="pt_BR or en."),
    check_authorship: bool = typer.Option(
        False, "--authorship", help="Screen against the reference library."
    ),
    llm: bool = typer.Option(False, "--llm", help="Use the local LLM for prose."),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Generate the full report — HTML, PDF, Markdown and JSON."""
    from retrack.ai import advise
    from retrack.analysis import analyze_file
    from retrack.analysis.score import export_musicxml
    from retrack.audio.io import load_audio
    from retrack.reports import ReportBundle, export_all
    from retrack.reverse import build_project, build_recipe

    console = _console()
    progress, callback = _progress_bar("Analysing")
    with progress:
        analysis = analyze_file(audio, progress=callback, use_cache=not no_cache)

    console.print("Building the project and recipe…")
    project = build_project(analysis, sr=analysis.sample_rate)
    recipe = build_recipe(analysis, project)

    console.print("Running the advisor…")
    advice = advise(analysis, use_llm=llm, language=language)

    originality = None
    if check_authorship:
        from retrack.authorship import ReferenceDatabase, screen_track
        from retrack.config import get_settings

        console.print("Screening against the reference library…")
        with ReferenceDatabase(get_settings().paths.reference_db) as database:
            if database.track_count() == 0:
                console.print(
                    "[yellow]The reference library is empty. "
                    "Add material with: retrack library add <folder>[/yellow]"
                )
            else:
                originality = screen_track(analysis, database)

    buffer = load_audio(audio, sr=44100, mono=True)
    out.mkdir(parents=True, exist_ok=True)
    score = export_musicxml(analysis, out / f"{audio.stem}.musicxml")

    bundle = ReportBundle(
        analysis=analysis, project=project, recipe=recipe, advice=advice,
        originality=originality, audio=buffer.mono(), sr=buffer.sr,
        language=language, score_file=str(score) if score else None,
    )

    console.print("Rendering reports…")
    written = export_all(
        bundle, out, stem=audio.stem,
        formats=tuple(f.strip() for f in formats.split(",") if f.strip()),
    )
    for key, path in written.items():
        console.print(f"  [green]{key:<9}[/green] {path}")
    if score:
        console.print(f"  [green]{'score':<9}[/green] {score}")


@app.command()
def export(
    audio: Path = typer.Argument(..., exists=True),
    out: Path = typer.Option(Path("exports"), "--out", "-o"),
    formats: str = typer.Option(
        "midi,dawproject,reaper,json", help="midi, dawproject, reaper, ableton, json, "
        "recipe, rekordbox, serato, mixxx — or 'all'."
    ),
    stems: bool = typer.Option(False, "--stems", help="Also render the separated stems."),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Export the reconstructed project to DAW and DJ formats."""
    from retrack.analysis import analyze_file
    from retrack.reverse import build_project, build_recipe
    from retrack.reverse.exporters import EXPORTERS

    console = _console()
    progress, callback = _progress_bar("Analysing")
    with progress:
        analysis = analyze_file(audio, progress=callback, use_cache=not no_cache,
                                write_stems=stems)

    project = build_project(analysis, sr=analysis.sample_rate)
    recipe = build_recipe(analysis, project)
    out.mkdir(parents=True, exist_ok=True)

    selected = (
        list(EXPORTERS)
        if formats.strip() == "all"
        else [f.strip() for f in formats.split(",") if f.strip()]
    )

    for key in selected:
        entry = EXPORTERS.get(key)
        if entry is None:
            console.print(f"[yellow]unknown format: {key}[/yellow]")
            continue
        label, extension, function = entry
        try:
            kwargs = {}
            if key == "recipe":
                kwargs["recipe"] = recipe
            if key in ("rekordbox", "serato", "mixxx", "json"):
                kwargs["analysis"] = analysis
            path = function(project, out / f"{audio.stem}{extension}", **kwargs)
            console.print(f"  [green]{key:<11}[/green] {path.name}  [dim]{label}[/dim]")
        except Exception as exc:
            console.print(f"  [red]{key:<11}[/red] failed: {exc}")


@app.command()
def learn(
    audio: Path = typer.Argument(..., exists=True),
    difficulty: str = typer.Option("beginner", help="beginner, intermediate or pro."),
    step: int = typer.Option(0, help="Show one step in full."),
    plan: bool = typer.Option(False, "--plan", help="Show the lesson plan instead."),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Print the step-by-step guide to rebuilding this track."""
    from retrack.analysis import analyze_file
    from retrack.learn import build_lesson_plan
    from retrack.reverse import build_project, build_recipe

    console = _console()
    progress, callback = _progress_bar("Analysing")
    with progress:
        analysis = analyze_file(audio, progress=callback, use_cache=not no_cache)

    project = build_project(analysis, sr=analysis.sample_rate)
    recipe = build_recipe(analysis, project, difficulty=difficulty)

    if plan:
        _print_lines(build_lesson_plan(recipe, difficulty=difficulty).summary_lines())
        return

    if step:
        target = next((s for s in recipe.steps if s.index == step), None)
        if target is None:
            console.print(f"[red]no step {step}[/red] (there are {len(recipe.steps)})")
            raise typer.Exit(1)
        console.rule(f"Step {target.index}: {target.title}")
        console.print(f"[dim]{target.category} · {target.difficulty} · "
                      f"~{target.estimated_minutes} min · bars "
                      f"{target.start_bar}-{target.end_bar}[/dim]\n")
        console.print(target.explanation + "\n")
        for instruction in target.instructions:
            console.print(f"  • {instruction}")
        if target.events:
            console.print(f"\n[dim]{len(target.events)} events on "
                          f"{len(target.lane_map)} lane(s)[/dim]")
        return

    console.print(recipe.as_text())


@app.command()
def authorship(
    audio: Path = typer.Argument(..., exists=True),
    json_out: Path | None = typer.Option(None, "--json"),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Screen a track against the reference library for reused material."""
    from retrack.analysis import analyze_file
    from retrack.authorship import ReferenceDatabase, screen_track
    from retrack.config import get_settings

    console = _console()
    settings = get_settings()

    with ReferenceDatabase(settings.paths.reference_db) as database:
        if database.track_count() == 0:
            console.print(
                "[yellow]The reference library is empty.[/yellow]\n"
                "Originality is measured against material you supply. Add some with:\n"
                "  retrack library add <folder>"
            )
            raise typer.Exit(1)

        progress, callback = _progress_bar("Analysing")
        with progress:
            analysis = analyze_file(audio, progress=callback, use_cache=not no_cache)

        console.print(f"Screening against {database.track_count()} reference track(s)…")
        report_data = screen_track(analysis, database)

    console.print()
    _print_lines(report_data.summary_lines())

    if json_out:
        import json

        json_out.write_text(
            json.dumps(report_data.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        console.print(f"\n[green]wrote[/green] {json_out}")


@app.command()
def setlist(
    folder: Path = typer.Argument(..., exists=True, help="Folder of tracks."),
    shape: str = typer.Option("arc", help="arc, rise or flat."),
    length: int = typer.Option(0, help="How many tracks (0 = all)."),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Plan a DJ set from a folder, ordered for tempo and key compatibility."""
    from retrack.analysis import analyze_file
    from retrack.audio.io import SUPPORTED_EXTENSIONS
    from retrack.live import format_setlist, plan_set

    console = _console()
    files = [
        p for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        console.print(f"[red]no audio files under {folder}[/red]")
        raise typer.Exit(1)

    console.print(f"Analysing {len(files)} tracks…")
    crate = []
    progress, _ = _progress_bar("Crate")
    with progress:
        task = progress.tasks[0].id
        for index, path in enumerate(files):
            progress.update(task, completed=(index + 1) / len(files),
                            description=f"Crate — {path.name[:34]}")
            try:
                crate.append(analyze_file(path, use_cache=not no_cache))
            except Exception as exc:
                console.print(f"[yellow]skipped {path.name}: {exc}[/yellow]")

    console.print()
    console.print(format_setlist(plan_set(crate, shape=shape, length=length or None)))


@app.command()
def demo(
    preset: str = typer.Option("techhouse", help="techhouse, techno, dnb or house_swing."),
    out: Path | None = typer.Option(None, "--out"),
    stems: bool = typer.Option(False, "--stems"),
) -> None:
    """Generate a royalty-free demo track with known ground truth."""
    import runpy

    root = Path(__file__).resolve().parents[2]
    script = root / "examples" / "generate_demo_track.py"
    if not script.exists():
        _console().print(f"[red]generator not found at {script}[/red]")
        raise typer.Exit(1)

    argv = ["generate_demo_track.py", "--preset", preset]
    if out:
        argv += ["--out", str(out)]
    if stems:
        argv.append("--stems")

    saved = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit:
        pass
    finally:
        sys.argv = saved


@app.command()
def gui() -> None:
    """Launch the graphical console."""
    from retrack.ui.app import main as gui_main

    raise typer.Exit(gui_main())


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------


@library_app.command("add")
def library_add(
    path: Path = typer.Argument(..., exists=True, help="File or folder to index."),
    analyze_too: bool = typer.Option(
        True, "--analyze/--no-analyze",
        help="Also run the full analysis, which enables musical (not just acoustic) matching.",
    ),
) -> None:
    """Add audio to the reference library."""
    from retrack.analysis import analyze_file
    from retrack.audio.io import SUPPORTED_EXTENSIONS
    from retrack.authorship import ReferenceDatabase
    from retrack.config import get_settings

    console = _console()
    files = (
        [path] if path.is_file()
        else [p for p in sorted(path.rglob("*"))
              if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    )
    if not files:
        console.print("[red]no audio files found[/red]")
        raise typer.Exit(1)

    with ReferenceDatabase(get_settings().paths.reference_db) as database:
        progress, _ = _progress_bar("Indexing")
        with progress:
            task = progress.tasks[0].id
            for index, file in enumerate(files):
                progress.update(task, completed=(index + 1) / len(files),
                                description=f"Indexing — {file.name[:32]}")
                try:
                    analysis = analyze_file(file) if analyze_too else None
                    database.add_track(
                        file,
                        title=analysis.title if analysis else "",
                        artist=analysis.artist if analysis else "",
                        bpm=analysis.bpm if analysis else 0.0,
                        key_name=analysis.key_name if analysis else "",
                        embedding=(
                            analysis.timbre.embedding
                            if analysis and analysis.timbre else None
                        ),
                    )
                except Exception as exc:
                    console.print(f"[yellow]skipped {file.name}: {exc}[/yellow]")
        console.print(f"\n[green]Library:[/green] {database.stats()}")


@library_app.command("list")
def library_list() -> None:
    """List what is in the reference library."""
    from rich.table import Table

    from retrack.authorship import ReferenceDatabase
    from retrack.config import get_settings

    with ReferenceDatabase(get_settings().paths.reference_db) as database:
        tracks = database.all_tracks()
        table = Table(title=f"Reference library ({len(tracks)} tracks)")
        for column in ("Artist", "Title", "BPM", "Key", "Duration"):
            table.add_column(column, overflow="fold")
        for track in tracks:
            table.add_row(
                track.artist or "—", track.title or Path(track.path).stem,
                f"{track.bpm:.1f}" if track.bpm else "—",
                track.key_name or "—",
                f"{track.duration / 60:.1f} min" if track.duration else "—",
            )
        _console().print(table)


@library_app.command("clear")
def library_clear(
    yes: bool = typer.Option(False, "--yes", help="Do not ask."),
) -> None:
    """Empty the reference library."""
    from retrack.authorship import ReferenceDatabase
    from retrack.config import get_settings

    path = get_settings().paths.reference_db
    if not yes and not typer.confirm(f"Delete the reference library at {path}?"):
        raise typer.Exit(0)
    with ReferenceDatabase(path) as database:
        for track in database.all_tracks():
            database.remove_track(track.id)
    _console().print("[green]library cleared[/green]")


# ---------------------------------------------------------------------------
# Plugins
# ---------------------------------------------------------------------------


@plugins_app.command("scan")
def plugins_scan(
    path: list[Path] = typer.Option(None, "--path", help="Extra folder to scan."),
    force: bool = typer.Option(False, "--force", help="Rescan everything."),
    timeout: float = typer.Option(20.0, help="Per-plugin timeout in seconds."),
) -> None:
    """Scan for VST3, CLAP and AU plugins."""
    from retrack.config import get_settings
    from retrack.plugins import PluginRegistry

    console = _console()
    settings = get_settings()
    directories = [Path(p) for p in settings.plugins.scan_paths] + list(path or [])

    with PluginRegistry() as registry:
        progress, _ = _progress_bar("Scanning")
        with progress:
            task = progress.tasks[0].id

            def callback(name: str, fraction: float) -> None:
                progress.update(task, completed=fraction, description=f"Scanning — {name[:32]}")

            results = registry.scan(
                directories or None, blacklist=settings.plugins.blacklist,
                timeout=timeout, force=force, progress=callback,
            )
        if not results:
            console.print(
                "[yellow]Nothing scanned.[/yellow] Plugin hosting needs pedalboard:\n"
                '  pip install -e ".[plugins]"'
            )
            return
        console.print(f"\n[green]{registry.stats()}[/green]")


@plugins_app.command("list")
def plugins_list(
    query: str = typer.Option("", help="Filter by name."),
    instruments: bool = typer.Option(False, "--instruments"),
) -> None:
    """List the plugins found by the last scan."""
    from rich.table import Table

    from retrack.plugins import PluginRegistry

    with PluginRegistry() as registry:
        found = (
            registry.search(query) if query
            else (registry.instruments() if instruments else registry.all_plugins())
        )
        table = Table(title=f"Plugins ({len(found)})")
        for column in ("Name", "Format", "Type", "Params", "Path"):
            table.add_column(column, overflow="fold")
        for plugin in found[:400]:
            table.add_row(
                plugin.name, plugin.format,
                "instrument" if plugin.is_instrument else "effect",
                str(plugin.parameters), plugin.path,
            )
        _console().print(table)


def main() -> int:
    """Entry point for the ``retrack`` script."""
    try:
        app()
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
