"""
cli.py
------
Rich-based terminal chat loop for SiliconSage.

Given a router callable and a mapping of agent-name -> agent instance, it:
  * prints a banner listing the loaded chips
  * reads questions in a loop
  * routes each question, shows a spinner while the agent works
  * prints the answer in a formatted panel, noting which agent handled it
  * exits cleanly on 'exit'/'quit'/'q' or Ctrl+C
"""

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()

# Friendly labels for each router key.
AGENT_LABELS = {
    "datasheet": "DatasheetAgent",
    "register": "RegisterAgent",
    "compare": "CompareAgent",
}


def _banner(chips: list[str]) -> None:
    chip_list = ", ".join(chips) if chips else "(none indexed)"
    body = (
        "[bold cyan]SiliconSage[/bold cyan] — Intelligent Embedded "
        "Datasheet Assistant\n\n"
        "[dim]Local RAG · MCP tools · AI agents · C++ vector search · "
        "MLX LLM[/dim]\n\n"
        f"[bold]Loaded chips:[/bold] {chip_list}\n"
        "[dim]Type your question. 'exit', 'quit' or 'q' to leave.[/dim]"
    )
    console.print(Panel(body, border_style="cyan", title="Welcome"))


def run_cli(router, agents: dict, chips: list[str]) -> None:
    """Start the interactive chat loop.

    router: callable(question) -> one of "datasheet"/"register"/"compare"
    agents: {key: agent_instance}
    chips:  list of loaded chip names (for the banner)
    """
    _banner(chips)

    while True:
        try:
            question = console.input("\n[bold green]you>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[cyan]Goodbye![/cyan]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[cyan]Goodbye![/cyan]")
            break

        key = router(question)
        agent = agents.get(key)
        label = AGENT_LABELS.get(key, key)
        if agent is None:
            console.print(f"[red]No agent available for '{key}'.[/red]")
            continue

        console.print(f"[dim]routed to {label}[/dim]")
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
                console=console,
            ) as progress:
                progress.add_task(description="thinking...", total=None)
                answer = agent.answer(question)
        except KeyboardInterrupt:
            console.print("\n[yellow]cancelled[/yellow]")
            continue
        except Exception as exc:  # noqa: BLE001 - surface errors, keep looping
            console.print(f"[red]Error: {exc}[/red]")
            continue

        console.print(
            Panel(answer, border_style="magenta", title=f"SiliconSage · {label}")
        )
