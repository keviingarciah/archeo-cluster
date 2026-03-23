"""Command-line interface for archeo-cluster."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from archeo_cluster import __version__
from archeo_cluster.config import get_settings
from archeo_cluster.core.clustering import KMeansAnalyzer
from archeo_cluster.core.detection import ObjectDetector
from archeo_cluster.core.output import SessionPaths, StorageManager
from archeo_cluster.core.output.metadata import SessionStatus
from archeo_cluster.core.spatial import run_spatial_analysis
from archeo_cluster.models import ClusteringConfig, DetectionConfig
from archeo_cluster.utils import setup_logging
from archeo_cluster.utils.performance import get_performance_summary, measure_stage, reset_collector

app = typer.Typer(
    name="archeo-cluster",
    help="Archaeological image analysis with OpenCV and K-Means clustering.",
    add_completion=False,
)

console = Console()


def open_folder(path: Path) -> None:
    """Open a folder in the system file manager.

    Args:
        path: Path to the folder to open.
    """
    system = platform.system()
    try:
        if system == "Darwin":  # macOS
            subprocess.run(["open", str(path)], check=True)
        elif system == "Windows":
            subprocess.run(["explorer", str(path)], check=True)
        else:  # Linux and others
            subprocess.run(["xdg-open", str(path)], check=True)
    except subprocess.CalledProcessError:
        console.print(f"[yellow]Could not open folder: {path}[/yellow]")


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"archeo-cluster version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    _version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-v",
            help="Show version and exit.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-V", help="Enable verbose output."),
    ] = False,
) -> None:
    """Archaeological image analysis with OpenCV and K-Means clustering."""
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(level=log_level)


@app.command()
def sessions(
    list_sessions: Annotated[
        bool,
        typer.Option("--list", "-l", help="List all sessions."),
    ] = False,
    latest: Annotated[
        bool,
        typer.Option("--latest", help="Show the latest session path."),
    ] = False,
) -> None:
    """Manage analysis sessions.

    View session history and get session paths for further analysis.
    """
    manager = StorageManager()

    if list_sessions:
        sessions_list = manager.list_sessions()
        if not sessions_list:
            console.print("[yellow]No sessions found.[/yellow]")
            return

        table = Table(title="Analysis Sessions")
        table.add_column("Session", style="cyan")
        table.add_column("Created", style="dim")
        table.add_column("Status", style="green")
        table.add_column("Path", style="dim")

        for paths in sessions_list:
            table.add_row(
                paths.metadata.name,
                paths.metadata.created_at.strftime("%Y-%m-%d %H:%M"),
                paths.metadata.status,
                str(paths.session_dir),
            )

        console.print(table)
        console.print()
        console.print(f"[dim]Storage location: {manager.base_dir}[/dim]")

    elif latest:
        latest_session = manager.get_latest_session()
        if latest_session:
            console.print(f"[green]{latest_session.session_dir}[/green]")
        else:
            console.print("[yellow]No sessions found.[/yellow]")

    else:
        console.print(f"[bold]Storage location:[/bold] {manager.base_dir}")
        console.print()
        console.print("Use --list to see all sessions or --latest to get the latest session path.")


@app.command()
def detect(
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", "-i", help="Directory containing input images."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Directory for output results (legacy mode)."),
    ] = None,
    session_name: Annotated[
        str | None,
        typer.Option("--session", "-s", help="Create/use session with this name."),
    ] = None,
    color: Annotated[
        str,
        typer.Option("--color", "-c", help="Target color in hex format."),
    ] = "#A98876",
    min_area: Annotated[
        int,
        typer.Option("--min-area", help="Minimum contour area in pixels."),
    ] = 50,
    max_area: Annotated[
        int,
        typer.Option("--max-area", help="Maximum contour area in pixels."),
    ] = 5000,
) -> None:
    """Detect archaeological objects in images using color segmentation.

    Results are stored in a centralized session directory by default,
    or in the specified output directory for legacy compatibility.
    """
    console.print(f"[bold blue]Detecting objects in {input_dir}[/bold blue]")

    config = DetectionConfig(
        target_color=color,
        min_area=min_area,
        max_area=max_area,
    )

    session_paths: SessionPaths | None = None

    if output_dir:
        results_dir = output_dir
        console.print("[dim]Using legacy output directory mode[/dim]")
    elif session_name:
        manager = StorageManager()
        session_paths = manager.create_session(
            name=session_name,
            config=config.model_dump(),
            input_dir=input_dir,
        )
        session_paths.metadata.update_status(SessionStatus.DETECTING)
        session_paths.save_metadata()
        results_dir = session_paths.detection_images_dir
        console.print(f"[dim]Session: {session_paths.session_dir}[/dim]")
    else:
        manager = StorageManager()
        session_paths = manager.create_session(
            name=input_dir.name or "detection",
            config=config.model_dump(),
            input_dir=input_dir,
        )
        session_paths.metadata.update_status(SessionStatus.DETECTING)
        session_paths.save_metadata()
        results_dir = session_paths.detection_images_dir
        console.print(f"[dim]Session: {session_paths.session_dir}[/dim]")

    detector = ObjectDetector(config=config)
    results = detector.process_directory(input_dir, results_dir)

    if results.image_count == 0:
        console.print("[yellow]No images found or processed.[/yellow]")
        if session_paths:
            session_paths.metadata.update_status(SessionStatus.ERROR)
            session_paths.save_metadata()
        raise typer.Exit(1)

    features = results.to_feature_rows()
    if features:
        df = pd.DataFrame(features)
        if session_paths:
            csv_path = session_paths.features_csv
        else:
            csv_path = results_dir.parent / "features.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        console.print(f"[green]Saved features to {csv_path}[/green]")

    if session_paths:
        session_paths.metadata.detection.image_count = results.image_count
        session_paths.metadata.detection.total_objects = results.total_objects
        session_paths.metadata.detection.images_processed = [r.image_name for r in results.results]
        session_paths.metadata.update_status(SessionStatus.DETECTION_DONE)
        session_paths.save_metadata()

    table = Table(title="Detection Summary")
    table.add_column("Image", style="cyan")
    table.add_column("Objects Detected", justify="right", style="green")

    for result in results.results:
        table.add_row(result.image_name, str(result.count))

    table.add_section()
    table.add_row("[bold]Total[/bold]", f"[bold]{results.total_objects}[/bold]")

    console.print(table)

    if session_paths:
        console.print()
        console.print(f"[dim]Session saved to: {session_paths.session_dir}[/dim]")


@app.command()
def cluster(
    input_csv: Annotated[
        Path,
        typer.Option("--input", "-i", help="Path to features CSV file."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Directory for output results."),
    ] = None,
    images_dir: Annotated[
        Path | None,
        typer.Option("--images-dir", help="Directory with processed images for visualization."),
    ] = None,
    max_k: Annotated[
        int,
        typer.Option("--max-k", help="Maximum clusters for elbow method."),
    ] = 10,
) -> None:
    """Perform K-Means clustering on detected features."""
    console.print(f"[bold blue]Clustering features from {input_csv}[/bold blue]")

    if not input_csv.exists():
        console.print(f"[red]Error: File not found: {input_csv}[/red]")
        raise typer.Exit(1)

    config = ClusteringConfig(max_k=max_k)
    analyzer = KMeansAnalyzer(config=config)

    if output_dir is None:
        output_dir = input_csv.parent / "clusters"

    results = analyzer.process_features_csv(
        input_csv,
        output_dir,
        images_dir=images_dir,
    )

    if results.image_count == 0:
        console.print("[yellow]No images could be processed.[/yellow]")
        raise typer.Exit(1)

    table = Table(title="Clustering Summary")
    table.add_column("Image", style="cyan")
    table.add_column("Optimal K", justify="right", style="magenta")
    table.add_column("Clusters", justify="right", style="green")

    for result in results.results:
        table.add_row(
            result.image_name,
            str(result.optimal_k),
            str(result.cluster_count),
        )

    console.print(table)
    console.print(f"[green]Results saved to {output_dir}[/green]")


@app.command()
def analyze(
    input_csv: Annotated[
        Path,
        typer.Option("--input", "-i", help="Path to clustered CSV file."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Directory for output plots."),
    ] = None,
) -> None:
    """Run spatial analysis on clustered data."""
    console.print(f"[bold blue]Analyzing {input_csv}[/bold blue]")

    if not input_csv.exists():
        console.print(f"[red]Error: File not found: {input_csv}[/red]")
        raise typer.Exit(1)

    if output_dir is None:
        output_dir = input_csv.parent / "analysis"

    desc_stats, ann_results = run_spatial_analysis(input_csv, output_dir)

    table = Table(title="Spatial Analysis - ANN Index")
    table.add_column("Cluster", style="cyan")
    table.add_column("R-Index", justify="right", style="magenta")
    table.add_column("Pattern", style="green")

    for result in ann_results:
        r_value = str(result.r_index) if result.r_index else "N/A"
        table.add_row(str(result.cluster_id), r_value, result.interpretation)

    console.print(table)
    console.print(f"[green]Analysis results saved to {output_dir}[/green]")


@app.command()
def pipeline(
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", "-i", help="Directory containing input images."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Output directory (legacy mode, not recommended)."),
    ] = None,
    session_name: Annotated[
        str | None,
        typer.Option("--session", "-s", help="Session name (auto-generated if not provided)."),
    ] = None,
    color: Annotated[
        str,
        typer.Option("--color", "-c", help="Target color in hex format."),
    ] = "#A98876",
    open_results: Annotated[
        bool,
        typer.Option("--open", help="Open results folder when complete."),
    ] = True,
) -> None:
    """Run the complete analysis pipeline: detect -> cluster -> analyze.

    By default, results are stored in a centralized session directory.
    Use --output-dir for legacy behavior.
    """
    # Reset performance collector for fresh metrics
    reset_collector()

    settings = get_settings()

    console.print("[bold blue]Running complete analysis pipeline[/bold blue]")
    console.print()

    session_paths: SessionPaths | None = None
    base_output: Path

    if output_dir:
        base_output = output_dir
        console.print("[dim]Using legacy output directory mode[/dim]")
    else:
        manager = StorageManager()
        name = session_name or input_dir.name or "analysis"
        session_paths = manager.create_session(
            name=name,
            input_dir=input_dir,
        )
        session_paths.metadata.update_status(SessionStatus.DETECTING)
        session_paths.save_metadata()
        base_output = session_paths.session_dir
        console.print(f"[dim]Session: {session_paths.session_dir}[/dim]")
        console.print(f"[dim]Storage location: {manager.base_dir}[/dim]")
        console.print()

    detection_config = DetectionConfig(
        target_color=color,
        min_area=settings.detection.min_area,
        max_area=settings.detection.max_area,
    )

    console.rule("[bold]Step 1: Object Detection[/bold]")

    detection_output = session_paths.detection_dir if session_paths else base_output

    detector = ObjectDetector(config=detection_config)

    # Measure detection stage performance
    with measure_stage("detection"):
        detection_results = detector.process_directory(input_dir, detection_output)

    if detection_results.total_objects == 0:
        console.print("[red]No objects detected. Pipeline stopped.[/red]")
        if session_paths:
            session_paths.metadata.update_status(SessionStatus.ERROR)
            session_paths.save_metadata()
        raise typer.Exit(1)

    features = detection_results.to_feature_rows()
    df = pd.DataFrame(features)

    if session_paths:
        features_csv = session_paths.features_csv
        session_paths.metadata.detection.image_count = detection_results.image_count
        session_paths.metadata.detection.total_objects = detection_results.total_objects
        session_paths.metadata.detection.images_processed = [
            r.image_name for r in detection_results.results
        ]
        session_paths.metadata.update_status(SessionStatus.DETECTION_DONE)
        session_paths.save_metadata()
    else:
        features_csv = base_output / "features.csv"

    df.to_csv(features_csv, index=False)
    console.print(
        f"Detected {detection_results.total_objects} objects in {detection_results.image_count} images"
    )
    console.print()

    console.rule("[bold]Step 2: K-Means Clustering[/bold]")
    clustering_config = ClusteringConfig(max_k=settings.clustering.max_k)
    analyzer = KMeansAnalyzer(config=clustering_config)

    if session_paths:
        clusters_dir = session_paths.clustering_dir
        images_for_viz = session_paths.detection_dir
        session_paths.metadata.update_status(SessionStatus.CLUSTERING)
        session_paths.save_metadata()
    else:
        clusters_dir = base_output / "clusters"
        images_for_viz = base_output

    # Measure clustering stage performance
    with measure_stage("clustering"):
        clustering_results = analyzer.process_features_csv(
            features_csv,
            clusters_dir,
            images_dir=images_for_viz,
        )

    if session_paths:
        session_paths.metadata.clustering.image_count = clustering_results.image_count
        session_paths.metadata.clustering.total_clusters = clustering_results.total_clusters
        session_paths.metadata.clustering.images_processed = [
            r.image_name for r in clustering_results.results
        ]
        session_paths.metadata.update_status(SessionStatus.CLUSTERING_DONE)
        session_paths.save_metadata()

    console.print(
        f"Created {clustering_results.total_clusters} clusters across {clustering_results.image_count} images"
    )
    console.print()

    console.rule("[bold]Step 3: Spatial Analysis[/bold]")

    if session_paths:
        plots_dir = session_paths.analysis_dir
        session_paths.metadata.update_status(SessionStatus.ANALYZING)
        session_paths.save_metadata()
    else:
        plots_dir = base_output / "plots"

    # Measure analysis stage performance
    with measure_stage("analysis"):
        for result in clustering_results.results:
            clustered_csv = clusters_dir / result.image_name / f"{result.image_name}_clustered.csv"
            if clustered_csv.exists():
                image_plots_dir = plots_dir / result.image_name
                run_spatial_analysis(clustered_csv, image_plots_dir)
                console.print(f"Analyzed {result.image_name}")

    if session_paths:
        session_paths.metadata.analysis.images_analyzed = len(clustering_results.results)
        # Add performance metrics to session metadata
        performance_summary = get_performance_summary()
        session_paths.metadata.performance = performance_summary
        session_paths.metadata.update_status(SessionStatus.COMPLETED)
        session_paths.save_metadata()

    # Display performance summary
    console.print()
    console.rule("[bold]Performance Summary[/bold]")
    performance = get_performance_summary()

    perf_table = Table(title="Pipeline Metrics")
    perf_table.add_column("Stage", style="cyan")
    perf_table.add_column("Duration (s)", style="green")
    perf_table.add_column("Peak Memory (MB)", style="yellow")

    if performance.detection:
        perf_table.add_row(
            "Detection",
            f"{performance.detection.duration_seconds:.3f}",
            f"{performance.detection.memory_peak_mb:.1f}",
        )
    if performance.clustering:
        perf_table.add_row(
            "Clustering",
            f"{performance.clustering.duration_seconds:.3f}",
            f"{performance.clustering.memory_peak_mb:.1f}",
        )
    if performance.analysis:
        perf_table.add_row(
            "Analysis",
            f"{performance.analysis.duration_seconds:.3f}",
            f"{performance.analysis.memory_peak_mb:.1f}",
        )

    perf_table.add_row(
        "[bold]Total[/bold]",
        f"[bold]{performance.total_duration_seconds:.3f}[/bold]",
        f"[bold]{performance.peak_memory_mb:.1f}[/bold]",
    )

    console.print(perf_table)
    console.print()

    console.print()
    console.print("[bold green]Pipeline complete![/bold green]")

    if session_paths:
        console.print(f"Session: {session_paths.session_dir}")
        console.print()
        console.print("[dim]Use 'archeo-cluster sessions --list' to see all sessions[/dim]")
        if open_results:
            open_folder(session_paths.session_dir)
    else:
        console.print(f"Results saved to: {base_output}")
        if open_results:
            open_folder(base_output)


if __name__ == "__main__":
    app()
