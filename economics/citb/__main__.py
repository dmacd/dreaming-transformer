"""One experiment entry point. The default command runs the registered campaign."""

import sys


def main(args):
    """Run the campaign, a dispatched worker phase, or publication from completed records."""
    action, *rest = args or ["campaign"]
    if action in ("--help", "-h", "help"):
        print(
            "python -m economics.citb [campaign | fetch | prepare | report [output-directory]]\n"
            "python -m economics.citb continuation PILOT_DIR [control|long|all]\n"
            "python -m economics.citb larger-exposure PILOT_DIR PREVIOUS_38_DIR\n"
            "python -m economics.citb exposure-report OUTPUT_DIR PREVIOUS_38_DIR\n"
            "python -m economics.citb continuation-report [output-directory]\n"
            "CITB_ROOT selects the persistent campaign directory. The default runs the registered cluster campaign."
        )
    elif action == "fetch":
        from .fetch import fetch, fetch_scorer

        fetch()
        fetch_scorer()
    elif action == "prepare":
        from .data import prepare

        prepare()
    elif action == "larger-exposure":
        from pathlib import Path
        from .exposure_campaign import run

        run(*(Path(p).resolve() for p in rest))
    elif action == "expand-bank":
        from .exposure import expand_bank

        expand_bank()
    elif action == "exposure-report":
        from pathlib import Path
        from .exposure_results import publish

        publish(*map(Path, rest))
    elif action == "warm":
        from .training import warm

        warm()
    elif action == "select-momentum":
        from .momentum_analysis import select

        select()
    elif action == "continuation-report":
        from pathlib import Path
        from .extension_results import publish

        publish(Path(rest[0]) if rest else Path("docs/citb-124m-extension"))
    elif action == "continuation":
        from pathlib import Path
        from .continuation_campaign import run

        run(Path(rest[0]).resolve(), rest[1] if len(rest) > 1 else "all")
    elif action == "campaign":
        from .campaign import campaign

        campaign()
    elif action == "report":
        from .report import publish
        from pathlib import Path

        publish(Path(rest[0]) if rest else Path("docs/citb-124m"))
    else:
        from .worker import dispatch

        dispatch(action, rest)


if __name__ == "__main__":
    main(sys.argv[1:])
