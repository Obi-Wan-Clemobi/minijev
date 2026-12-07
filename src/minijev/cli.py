"""The minijev command line.

    minijev ask "Help! My payouts have failed for 3 days." "Is this urgent?"
    minijev ask "…" "Which team?" --type choice --options billing technical sales
    minijev ask "…" "How upset?" --type score --levels calm annoyed angry
    minijev ask --json request.json                  # a full {state, questions} request
    minijev serve --port 8000                         # the HTTP API for the web app
    minijev sessions --help                           # training data from your Claude Code sessions

Settings come from ./minijev.env and MINIJEV_* variables (run from poc/ to use its calibration).
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["sessions"]:
        from .sessions.cli import main as sessions_main
        return sessions_main(argv[1:])
    ap = argparse.ArgumentParser(prog="minijev", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question (or a JSON request) with one forward pass")
    a.add_argument("state", nargs="?", help="the text the question is about")
    a.add_argument("question", nargs="?", help="the question")
    a.add_argument("--type", choices=["noul", "choice", "score"], default="noul")
    a.add_argument("--options", nargs="+", help="Choice options")
    a.add_argument("--levels", nargs="+", help="Score levels, lowest first")
    a.add_argument("--json", dest="request", help="a request file, or - for stdin (keeps private input off disk): "
                   "{\"state\": …, \"questions\": {…}}")
    a.add_argument("--model", help="override MINIJEV_MODEL")
    a.add_argument("--minimal", action="store_true", help="print the frozen minimal response")
    a.add_argument("--unsure-below", type=float, metavar="C", help="confidence below C gives the label 'unsure'")
    a.add_argument("--logprobs", action="store_true", help="with --minimal: include the probabilities")
    s = sub.add_parser("serve", help="start the HTTP API")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    # Listed here only for `minijev --help`; the check at the top of main() dispatches `sessions`.
    sub.add_parser("sessions", help="training data from your Claude Code sessions (minijev sessions --help)")
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("minijev.api.server:app", host=args.host, port=args.port)
        return

    if args.request:
        if args.request == "-":
            req = json.load(sys.stdin)
        else:
            with open(args.request) as f:
                req = json.load(f)
    else:
        if not (args.state and args.question):
            ap.error("ask needs STATE and QUESTION, or --json FILE")
        q: dict = {"type": args.type, "instructions": args.question}
        if args.type == "choice":
            if not args.options:
                ap.error("--type choice needs --options")
            q["criteria"] = {o: None for o in args.options}
        if args.type == "score":
            if not args.levels:
                ap.error("--type score needs --levels")
            q["criteria"] = args.levels
        req = {"state": args.state, "questions": {"q": q}}

    from .judge import ask
    from .loader import load_engine
    engine = load_engine(args.model)
    json.dump(ask(engine, req, minimal=args.minimal, unsure_below=args.unsure_below, logprobs=args.logprobs),
              sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
