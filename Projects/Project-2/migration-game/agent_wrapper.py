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
    wrapper -> runner   {"ok": <action>}                the agent's answer
                        {"error": "<traceback>"}        agent() raised an exception
    runner -> wrapper   {"stop": true}                  end of the match

Anything the submission prints goes to stderr, so it cannot disturb the protocol.
Only the Python standard library is used here.
"""

import importlib.util
import json
import os
import sys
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
    """Change into `folder`, import its main.py and return the agent function.

    Raises an exception if main.py is missing or does not define agent().
    """
    os.chdir(folder)
    sys.path.insert(0, folder)          # lets main.py import helper modules from its folder
    spec = importlib.util.spec_from_file_location("main", os.path.join(folder, "main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "agent", None)):
        raise AttributeError("main.py does not define agent(observation, configuration)")
    return module.agent

####################################


def to_json_action(action):
    """Turn the agent's return value into something JSON can carry.

    Numbers (also numpy numbers, via .item()) are sent as numbers, NaN and
    infinities included. Anything else that JSON can encode is sent as it is
    (e.g. None, a list); other objects are sent as their repr text. The game
    counts everything that is not a number as a failure.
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
        agent = load_agent(os.path.abspath(sys.argv[1]))
    except BaseException:
        send({"error": traceback.format_exc()})
        return
    send({"ready": True})

    for line in sys.stdin:
        request = json.loads(line)
        if request.get("stop"):
            return
        try:
            action = agent(Struct(request["observation"]), Struct(request["configuration"]))
            send({"ok": to_json_action(action)})
        except BaseException:
            send({"error": traceback.format_exc()})

####################################


if __name__ == "__main__":
    main()
