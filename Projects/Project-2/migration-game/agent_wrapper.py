"""Wrapper that runs one submission and talks to the runner over stdin/stdout.

This script is owned by the organisers, not by the students. The runner starts
it as a separate process for every agent (see agent_worker.py):

    python -u agent_wrapper.py agents/<name>

It changes into the submission folder (so models load by relative path),
imports main.py once, and then answers one request per turn. The protocol is
one JSON object per line:

    wrapper -> runner   {"ready": true}                 main.py was imported
                        {"error": "<traceback>"}        importing failed (then exits)
    runner -> wrapper   {"observation": {...}, "configuration": {...}}
    wrapper -> runner   {"ok": <action>}                agent() returned in time
                        {"timeout": <action>}           agent() did not return within actTimeout:
                                                        the current value of action.value
                        {"error": "<traceback>"}        agent() raised an exception
    runner -> wrapper   {"stop": true}                  end of the match

The agent function may take a third argument:

    def agent(observation, configuration, action): ...

`action` is a fresh Action object every turn, with action.value = 0. The agent
may update action.value as often as it likes while computing. Each turn the
wrapper runs agent() in a background thread and waits until it returns or until
actTimeout seconds have passed. In the second case it sends the current value of
action.value; agent() is then still running, and the runner stops this process.
An agent with only two arguments plays 0 in that case.

Anything the submission prints goes to stderr, so it cannot disturb the protocol.
Only the Python standard library is used here.
"""

import importlib.util
import inspect
import json
import os
import sys
import threading
import traceback


class Struct(dict):
    """A dict whose entries can also be read as attributes.

    rules.md promises agents both styles: observation.x and observation["x"].
    """

    def __getattr__(self, name):
        """Return self[name]; a missing key raises AttributeError like a normal attribute."""
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    ####################################

####################################


def load_agent(folder):
    """Change into `folder`, import its main.py and return the module.

    Raises an exception if main.py is missing or does not define agent().
    """
    os.chdir(folder)
    sys.path.insert(0, folder)          # lets main.py import helper modules from its folder
    spec = importlib.util.spec_from_file_location("main", os.path.join(folder, "main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "agent", None)):
        raise AttributeError("main.py does not define agent(observation, configuration)")
    return module

####################################


def to_json_action(action):
    """Turn the agent's return value into something JSON can carry.

    Numbers (also numpy numbers, via .item()) are sent as numbers, NaN and
    infinities included. Anything else that JSON can encode is sent as it is
    (e.g. None, a list); other objects are sent as their repr text. The game
    counts everything that is not a number as an error.
    """
    if hasattr(action, "item") and callable(action.item) and getattr(action, "size", 1) == 1:
        try:
            action = action.item()      # numpy scalar or 1-element array -> Python number
        except Exception:
            pass
    try:
        json.dumps(action)
        return action
    except (TypeError, ValueError):
        return repr(action)

####################################


class Action:
    """The third argument of agent(observation, configuration, action).

    The agent stores its current choice in action.value (any number of times
    while it computes). If agent() does not return within the time limit, the
    value stored last is played. A new Action, with value 0, is made every turn.
    """

    def __init__(self):
        """Start with the default action 0."""
        self.value = 0.0

    ####################################

####################################


def takes_action_argument(agent):
    """True if the agent function accepts a third argument (the Action), False if only two."""
    try:
        inspect.signature(agent).bind(None, None, None)
        return True
    except TypeError:
        return False

####################################


def run_agent(agent, observation, configuration, time_limit):
    """Call agent() in a background thread and wait at most `time_limit` seconds.

    The agent gets a fresh Action (value 0) as third argument if it accepts one.
    Returns the message for the runner:
      {"ok": action}       agent() returned in time,
      {"error": text}      agent() raised an exception in time,
      {"timeout": action}  agent() is still running; action = the current value
                           of action.value (0 if the agent did not change it).
    """
    action = Action()
    args = (observation, configuration, action) if takes_action_argument(agent) else (observation, configuration)
    result = {}

    def call():
        """Body of the thread: call agent() and keep its result or its exception."""
        try:
            result["ok"] = to_json_action(agent(*args))
        except BaseException:
            result["error"] = traceback.format_exc()

    ####################################

    thread = threading.Thread(target=call, daemon=True)   # daemon: does not keep the process alive
    thread.start()
    thread.join(timeout=time_limit)
    if thread.is_alive():
        return {"timeout": to_json_action(action.value)}
    return result

####################################


def main():
    """Import the submission given on the command line and answer requests until told to stop."""
    # The protocol uses the real stdout; everything else written to stdout
    # (print() in the submission, also from C code) is redirected to stderr.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(message):
        """Write one JSON message to the runner."""
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    ####################################

    try:
        module = load_agent(os.path.abspath(sys.argv[1]))
    except BaseException:
        send({"error": traceback.format_exc()})
        return
    send({"ready": True})

    for line in sys.stdin:
        request = json.loads(line)
        if request.get("stop"):
            return
        configuration = Struct(request["configuration"])
        send(run_agent(module.agent, Struct(request["observation"]), configuration,
                       configuration["actTimeout"]))

####################################


if __name__ == "__main__":
    main()
