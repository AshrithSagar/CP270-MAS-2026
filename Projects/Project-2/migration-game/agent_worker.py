"""Run every submission in its own process, with a time limit per turn.

The submission's code is never imported into the game process. For every player
the runner (run_match.py) starts an AgentProcess, which runs the wrapper script
agent_wrapper.py on the submission folder as a separate Python process and talks
to it over stdin/stdout, one JSON object per line (the protocol is described in
agent_wrapper.py).

In the official tournament every agent additionally runs in its own sandboxed
container (no network, read-only file system except /tmp, 1 CPU, 1 GB of memory).

Time limits:

* If agent() does not return within actTimeout seconds, the wrapper reports
  the current value of action.value (the agent's optional third argument),
  which is then played. action.value is 0 at the start of every turn, so an
  agent that did not update it plays 0 (anything that is not a number is
  replaced by d = 0). The turn counts as a timeout. The process is then killed
  and a fresh one is started for the next turn. The fresh one imports main.py
  again, so anything the agent kept in memory is lost.
* If even the wrapper does not report within actTimeout + actTimeoutGrace
  seconds, the agent plays d = 0; this also counts as a timeout, with the same restart.
* If the process dies by itself (a crash), it is not restarted: the player
  plays d = 0 for the rest of the game.
* Starting the process and importing main.py must finish within importTimeout seconds.
"""

import json
import os
import queue
import subprocess
import sys
import threading

# Directory of this file; agent_wrapper.py lies next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
WRAPPER = os.path.join(HERE, "agent_wrapper.py")

class AgentProcess:
    """One submission running in its own process.

    Usage per turn: send(observation, configuration), then receive(seconds).
    receive() returns the action, or None if the agent failed this turn (error,
    timeout, dead process); `self.last_problem` then says what happened.
    """

    def __init__(self, folder, name, import_timeout):
        """Start the submission in `folder` and wait until its main.py is imported."""
        self.folder = os.path.abspath(folder)
        self.name = name
        self.import_timeout = import_timeout
        self.alive = False
        self.load_error = None
        self.last_problem = None
        self.last_error = None
        self.timeout_action = None      # value of `action` played after the last timeout
        self.crash_reported = False     # used by the runner to report a crash only once
        self._start()

    ####################################

    def _read_messages(self, stdout, messages):
        """Background thread: put every JSON message from the wrapper into `messages`; None at the end."""
        for line in stdout:
            try:
                messages.put(json.loads(line))
            except json.JSONDecodeError:
                pass                    # not a protocol line: ignore it
        messages.put(None)              # the process has exited

    ####################################

    def _start(self):
        """Start the wrapper and wait for its "ready" message (at most import_timeout seconds)."""
        command = [sys.executable, "-u", WRAPPER, self.folder]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        self.messages = queue.Queue()
        threading.Thread(target=self._read_messages, args=(self.process.stdout, self.messages),
                         daemon=True).start()
        try:
            message = self.messages.get(timeout=self.import_timeout)
        except queue.Empty:
            message = {"error": f"starting and importing main.py took more than {self.import_timeout} s"}
        if message is None:
            message = {"error": "the process exited while importing main.py"}
        if message.get("ready"):
            self.alive = True
        else:
            self.load_error = message.get("error", "unknown error")
            self._kill()

    ####################################

    def _kill(self):
        """Stop the process immediately."""
        self.alive = False
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()

    ####################################

    def send(self, observation, configuration):
        """Send this turn's request (does nothing if the process is not alive)."""
        if self.alive:
            try:
                self.process.stdin.write(json.dumps({"observation": observation,
                                                     "configuration": configuration}) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass                    # the process died; receive() will notice

    ####################################

    def receive(self, seconds):
        """Wait at most `seconds` for this turn's message from the wrapper.

        The wrapper itself stops waiting for agent() after actTimeout seconds, so
        `seconds` should be a little longer (actTimeout + actTimeoutGrace).

        Returns the action, or None if there is none. `self.last_problem` says what happened:
          None      agent() returned in time,
          "timeout" agent() did not return within actTimeout: the value of its
                    action.value is returned (self.timeout_action; None if
                    the wrapper did not even report in time). The process is
                    killed and a fresh one is started for the next turn,
          "error"   agent() raised an exception (the process keeps running),
          "dead"    the process is not running (crashed, or never loaded).
        """
        self.last_problem = None
        self.timeout_action = None
        if not self.alive:
            self.last_problem = "dead"
            return None
        try:
            message = self.messages.get(timeout=max(0.0, seconds))
        except queue.Empty:
            message = {"timeout": None}   # not even the wrapper answered
        if message is None:
            self.last_problem = "dead"  # crashed during agent(): not restarted
            self._kill()
            return None
        if "timeout" in message:
            self.last_problem = "timeout"
            self.timeout_action = message["timeout"]
            self._kill()
            self._start()               # fresh process for the next turn
            return self.timeout_action
        if "error" in message:
            self.last_problem = "error"
            self.last_error = message["error"]
            return None
        return message.get("ok")

    ####################################

    def close(self):
        """Ask the wrapper to stop, and kill it if it does not stop quickly."""
        if self.alive:
            try:
                self.process.stdin.write(json.dumps({"stop": True}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=2.0)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                pass
        self._kill()

    ####################################

####################################
