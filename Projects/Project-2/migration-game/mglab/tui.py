"""Terminal UI for running and browsing experiments (textual).

    uv sync --group tui
    uv run python -m mglab tui

Run tab:     pick agents, match or tournament, options; the run itself is `python -m mglab ...`
             in a subprocess (so exactly the CLI / course code), its output is streamed live.
Results tab: experiments in exps/ (newest first); select one to see its scores, or mark several
             with space and press c to compare them.
"""

import asyncio
import os
import re
import signal
import sys

from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RadioButton,
    RadioSet,
    RichLog,
    SelectionList,
    TabbedContent,
    TabPane,
)

from . import GAME_DIR, results, runner

PROGRESS = re.compile(r"^\[(\d+)/(\d+)\]")


class MglabApp(App):
    TITLE = "Migration game lab"
    CSS = """
    #options { width: 38; padding: 0 1; }
    #options Input { margin-bottom: 1; }
    #agents { height: 12; }
    #output { padding: 0 1; }
    #buttons { height: auto; }
    #buttons Button { margin-right: 1; }
    #exps { height: 1fr; }
    #scores { height: 1fr; }
    """
    BINDINGS = [
        ("r", "refresh", "Refresh results"),
        ("c", "compare", "Compare marked"),
        ("space", "mark", "Mark/unmark"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self):
        super().__init__()
        self.proc = None
        self.marked = set()

    # ------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="run"):
            with TabPane("Run", id="run"):
                with Horizontal():
                    with VerticalScroll(id="options"):
                        yield Label("Agents")
                        yield SelectionList(
                            *[
                                (name, digit, True)
                                for digit, name, _ in runner.list_agents()
                            ],
                            id="agents",
                        )
                        with RadioSet(id="mode"):
                            yield RadioButton(
                                "Tournament", value=True, id="mode-tournament"
                            )
                            yield RadioButton("Match", id="mode-match")
                        yield Label("Name (empty = timestamp)")
                        yield Input(placeholder="e.g. mpc-vs-rule", id="name")
                        yield Label("Seed (tournament)")
                        yield Input(placeholder="random", id="seed", type="integer")
                        yield Label("Parallel matches (1 = official)")
                        yield Input(value="1", id="jobs", type="integer")
                        yield Label("Overrides KEY=VALUE ...")
                        yield Input(placeholder="e.g. turns=20", id="sets")
                        yield Checkbox("Quick MPC search", id="quick")
                        yield Input(value="0.15", id="quick-seconds", type="number")
                        yield Label("Sandbox (official limits: 1 CPU, 1 GB)")
                        with RadioSet(id="sandbox"):
                            yield RadioButton(
                                "off (course default)", value=True, id="sandbox-off"
                            )
                            yield RadioButton("limits", id="sandbox-limits")
                            yield RadioButton("docker", id="sandbox-docker")
                    with Vertical(id="output"):
                        with Horizontal(id="buttons"):
                            yield Button("Run", id="start", variant="success")
                            yield Button(
                                "Stop", id="stop", variant="error", disabled=True
                            )
                        yield ProgressBar(id="progress", show_eta=True)
                        yield RichLog(
                            id="log", highlight=False, markup=False, wrap=False
                        )
            with TabPane("Results", id="results"):
                with Vertical():
                    yield Label(
                        "Experiments (enter: show, space: mark, c: compare marked, r: refresh)"
                    )
                    yield DataTable(id="exps", cursor_type="row")
                    yield DataTable(id="scores")
        yield Footer()

    def on_mount(self):
        self.action_refresh()

    # ------------------------------------------------------------ run tab
    def build_command(self):
        """The `python -m mglab ...` command for the current options."""
        digits = [str(d) for d in self.query_one("#agents", SelectionList).selected]
        if not digits:
            raise ValueError("select at least one agent")
        is_match = self.query_one("#mode-match", RadioButton).value
        cmd = [sys.executable, "-u", "-m", "mglab"]
        cmd += ["match", *digits] if is_match else ["tournament", "--digits", *digits]
        name = self.query_one("#name", Input).value.strip()
        if name:
            cmd += ["--name", name]
        if not is_match:
            seed = self.query_one("#seed", Input).value.strip()
            jobs = self.query_one("#jobs", Input).value.strip() or "1"
            if seed:
                cmd += ["--seed", seed]
            cmd += ["--jobs", jobs]
        sets = self.query_one("#sets", Input).value.split()
        if sets:
            cmd += ["--set", *sets]
        if self.query_one("#quick", Checkbox).value:
            cmd += ["--quick", self.query_one("#quick-seconds", Input).value or "0.15"]
        for mode in ("limits", "docker"):
            if self.query_one(f"#sandbox-{mode}", RadioButton).value:
                cmd += ["--sandbox", mode]
        return cmd

    @on(Button.Pressed, "#start")
    def start_run(self):
        log = self.query_one("#log", RichLog)
        try:
            cmd = self.build_command()
        except ValueError as err:
            self.notify(str(err), severity="error")
            return
        log.clear()
        log.write("$ " + " ".join(["python"] + cmd[2:]))
        self.query_one("#progress", ProgressBar).update(total=None, progress=0)
        self.run_command(cmd)

    @on(Button.Pressed, "#stop")
    def stop_run(self):
        if self.proc and self.proc.returncode is None:
            self.proc.send_signal(
                signal.SIGINT
            )  # lets the course code close the agent processes
            self.query_one("#log", RichLog).write("[stopping ...]")

    @work(exclusive=True, group="run")
    async def run_command(self, cmd):
        log = self.query_one("#log", RichLog)
        bar = self.query_one("#progress", ProgressBar)
        self.query_one("#start", Button).disabled = True
        self.query_one("#stop", Button).disabled = False
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=GAME_DIR,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                text = line.decode(errors="replace").rstrip()
                log.write(text)
                m = PROGRESS.match(text)
                if m:
                    bar.update(total=int(m.group(2)), progress=int(m.group(1)))
            code = await self.proc.wait()
            log.write(f"[finished, exit code {code}]")
            if code == 0:
                self.notify("run finished")
                self.action_refresh()
        finally:
            self.query_one("#start", Button).disabled = False
            self.query_one("#stop", Button).disabled = True

    # ------------------------------------------------------------ results tab
    def action_refresh(self):
        table = self.query_one("#exps", DataTable)
        table.clear(columns=True)
        table.add_columns(" ", "experiment", "created", "players", "notes")
        for r in results.experiments():
            mark = "*" if r["folder"] in self.marked else " "
            table.add_row(
                mark,
                r["name"],
                r["created"][:19],
                str(len(r["players"])),
                r["note"],
                key=r["folder"],
            )

    @on(DataTable.RowSelected, "#exps")
    def show_experiment(self, event: DataTable.RowSelected):
        self.show_scores([event.row_key.value])

    def action_mark(self):
        table = self.query_one("#exps", DataTable)
        if not table.row_count:
            return
        folder = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        self.marked ^= {folder}
        table.update_cell(
            folder, table.ordered_columns[0].key, "*" if folder in self.marked else " "
        )

    def action_compare(self):
        if len(self.marked) < 2:
            self.notify("mark at least two experiments with space", severity="warning")
            return
        self.show_scores(sorted(self.marked))

    def show_scores(self, folders):
        table = self.query_one("#scores", DataTable)
        table.clear(columns=True)
        if len(folders) == 1:
            rows = results.scores(folders[0])
            if rows and "single" in rows[0]:
                table.add_columns(
                    "player",
                    "total",
                    "single",
                    "pairs",
                    "all",
                    "matches",
                    "timeouts",
                    "errors",
                )
                for r in rows:
                    table.add_row(
                        r["player"],
                        f"{r['total']:.2f}",
                        f"{r['single']:.2f}",
                        f"{r['pairs']:.2f}",
                        f"{r['all']:.2f}",
                        str(r["matches"]),
                        str(r["timeouts"]),
                        str(r["errors"]),
                    )
            else:
                table.add_columns(
                    "player", "score", "share", "money", "timeouts", "errors"
                )
                for r in rows:
                    table.add_row(
                        r["player"],
                        f"{r['total']:.4f}",
                        f"{r['share']:.4f}",
                        f"{r['money']:.4f}",
                        str(r["timeouts"]),
                        str(r["errors"]),
                    )
        else:
            per = [
                {r["player"]: r["total"] for r in results.scores(f)} for f in folders
            ]
            players = sorted(
                {p for t in per for p in t},
                key=lambda p: -sum(t.get(p, 0.0) for t in per),
            )
            table.add_columns("player", *[os.path.basename(f) for f in folders])
            for p in players:
                table.add_row(p, *[f"{t[p]:.2f}" if p in t else "-" for t in per])


def run():
    MglabApp().run()
