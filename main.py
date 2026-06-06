"""Ingest a call: transcribe -> extract insights -> store in Postgres.

Usage:
    python main.py --audio conversation_success.aac \
        --prospect P001 --salesperson S001 --outcome won

Run once before first use to create tables:
    python main.py --init-db
"""
import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from call_insights.core.logging import get_logger, setup_logging
from call_insights.db.connection import init_db
from call_insights.ingestion.pipeline import process_call
from call_insights.schemas.insights import CounselorEvaluation

console = Console()
log = get_logger("main")

def _render_evaluation(call_id: int, ev: CounselorEvaluation) -> None:
    """Pretty-print the stored call: a summary table + the full structured JSON."""
    console.print(Panel.fit(f"[bold green]✓ Stored call #{call_id}[/bold green]", border_style="green"))

    table = Table(title="Insights summary", header_style="bold cyan", show_header=True)
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Alignment score", f"{ev.alignment_score}/10")
    table.add_row("Sentiment trend", ev.sentiment_trend)
    table.add_row("Top topics", ", ".join(ev.frequent_topics) or "—")
    table.add_row("Primary goals", ", ".join(ev.primary_goals) or "—")
    table.add_row("Objections", str(len(ev.objections_tracked)))
    table.add_row("Missed opportunities", str(len(ev.missed_opportunities)))
    console.print(table)

    console.print("[dim]Full evaluation:[/dim]")
    console.print_json(ev.model_dump_json())

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and analyze a sales call.")
    parser.add_argument("--audio", help="Path to the call audio file (e.g. .mp3/.aac).")
    parser.add_argument("--prospect", help="Prospect/customer id (links calls over time).")
    parser.add_argument("--salesperson", help="Salesperson/agent id.")
    parser.add_argument(
        "--outcome", default="pending", choices=["won", "lost", "pending"],
        help="Call outcome.",
    )
    parser.add_argument("--speakers", type=int, default=2, help="Number of speakers.")
    parser.add_argument("--init-db", action="store_true", help="Create tables and exit.")
    args = parser.parse_args()
    setup_logging()

    if args.init_db:
        init_db()
        console.print(Panel.fit("[green]✓ Database initialized[/green]", border_style="green"))
        return

    if not (args.audio and args.prospect and args.salesperson):
        parser.error("--audio, --prospect and --salesperson are required to ingest a call.")

    init_db()  # idempotent; ensures tables exist
    with console.status("[cyan]Transcribing, analyzing, storing…[/cyan]"):
        call_id, evaluation = process_call(
            audio_path=args.audio,
            prospect_id=args.prospect,
            salesperson_id=args.salesperson,
            outcome=args.outcome,
            num_speakers=args.speakers,
        )
    _render_evaluation(call_id, evaluation)

if __name__ == "__main__":
    main()
