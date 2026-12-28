"""python -m ev_pricing read | measure | network | ... | all | serve | job "agent graph 1" """

import argparse
import logging


def main() -> None:
    from . import pipeline

    parser = argparse.ArgumentParser(prog="ev_pricing", description="A price for every charger and every hour")
    parser.add_argument("what", nargs="+", help=f"steps ({', '.join(pipeline.STEPS)}), all, serve, or: job <name>")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.what == ["serve"]:
        import uvicorn

        uvicorn.run("ev_pricing.api:app", host=args.host, port=args.port)
    elif args.what[0] == "job":
        from . import jobs

        jobs.do(" ".join(args.what[1:]))
    else:
        steps = list(pipeline.STEPS) if args.what == ["all"] else args.what
        unknown = [w for w in steps if w not in pipeline.STEPS]
        if unknown:
            parser.error(f"unknown step: {', '.join(unknown)}")
        for name in steps:
            pipeline.run(name)


if __name__ == "__main__":
    main()
