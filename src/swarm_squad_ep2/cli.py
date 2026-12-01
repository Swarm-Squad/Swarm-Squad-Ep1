"""Command-line entrypoint for Swarm Squad Ep2."""

from __future__ import annotations

import argparse
from typing import Sequence

from swarm_squad_ep2 import runtime


def _run_gui(args: argparse.Namespace) -> int:
    return int(
        runtime.launch(
            mode="dual",
            monitor=not args.no_monitor,
            detach=bool(getattr(args, "detach", False)),
        )
    )


def _run_services(args: argparse.Namespace) -> int:
    if args.simulation_only and args.gui_only:
        raise SystemExit("--simulation-only and --gui-only are mutually exclusive")
    mode: runtime.ServiceMode = "dual"
    if args.simulation_only:
        mode = "simulation"
    elif args.gui_only:
        mode = "gui"
    return int(
        runtime.launch(
            mode=mode,
            monitor=not args.no_monitor,
            detach=bool(getattr(args, "detach", False)),
        )
    )


def _run_stop(args: argparse.Namespace) -> int:  # noqa: ARG001
    return int(runtime.stop())


def _run_status(args: argparse.Namespace) -> int:  # noqa: ARG001
    return int(runtime.status())


def _run_demo(args: argparse.Namespace) -> int:
    """Headless run of one arm, the same construction the Stage 6 tables used."""
    from swarm_squad_ep1.research.scenarios import JammingZoneSpec, Scenario
    from swarm_squad_ep2.plane import swarm_bridge as bridge

    zones = (
        []
        if args.no_jamming
        else [
            JammingZoneSpec(
                center=(10.0, 40.0, 10.0),
                radius=args.zone_radius,
                obstacle_type="high_jam",
            )
        ]
    )
    scenario = Scenario(
        name=f"ep2_{args.arm}_N{args.n}_s{args.seed}",
        seed=args.seed,
        num_agents=args.n,
        agent_init_positions=bridge._default_starts(args.n),
        max_steps=args.steps,
        jamming_zones=zones,
    )

    plane_kwargs = None
    if args.arm != "baseline":
        plane_kwargs = dict(
            F=args.F,
            byzantine=list(args.byzantine),
            attack=args.attack,
            sep_mode=args.sep_mode,
            enforce_g1=False,
            probe_g1=True,
        )

    out = bridge.run_distributed(scenario, arm=args.arm, plane_kwargs=plane_kwargs)
    plane = out["plane"]

    print(f"\narm={args.arm}  N={args.n}  seed={args.seed}")
    print(f"  progress toward target : {out['progress_frac']:.3f}")
    print(f"  final distance         : {out['final_dist_m']} m")
    print(f"  mean link quality      : {out['result'].avg_comm_quality:.3f}")
    print(f"  min true separation    : {out['min_separation_m']} m")
    if plane:
        print(
            f"  authority mix          : A3 quorum {100 * plane['a3_rate']:.2f}%"
            f"  A2 own {100 * plane['a2_rate']:.2f}%"
            f"  A0 controller {100 * plane['a0_rate']:.2f}%"
            f"  A1 escape {100 * plane['a1_rate']:.2f}%"
            f"  brake {100 * plane['brake_rate']:.2f}%"
        )
        print(f"  envelope violations    : {plane['unsafe_true']} (ground truth)")
    return 0


def _run_research(args: argparse.Namespace) -> int:
    """Forward to the paper harness: demo, red-team, or regenerate the documents."""
    rest = list(args.research_args)
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest or rest[0] in ("-h", "--help"):
        print(
            "usage: swarm-squad-ep2 research <command> [args]\n\n"
            "  demo [--n N --arm ARM ...]   Stage 6 demo on the simulator (see `demo --help`)\n"
            "  redteam [--trials N]        Stage 5 failure classes against the gate\n"
            "  rebuild-docs                regenerate docs/research/integration_spec.md and\n"
            "                              literature_matrix.md from docs/research/results\n"
            "  tvt <reproduce|gate|spoof|speed|pair|manuscript|seed0|all>\n"
            "                              Section VI follow-on tables\n"
            "  adaptive <manifest|development|heldout>\n"
            "                              failure-selective mixed-world study\n"
        )
        return 0

    command, rest = rest[0], rest[1:]
    if command == "demo":
        from swarm_squad_ep2.research.demo_stage6 import main as demo_main

        return int(demo_main(rest))
    if command == "redteam":
        from swarm_squad_ep2.research.redteam import main as redteam_main

        return int(redteam_main(rest))
    if command == "tvt":
        from swarm_squad_ep2.research.tvt_campaign import main as tvt_main

        return int(tvt_main(rest))
    if command == "adaptive":
        from swarm_squad_ep2.research.adaptive_liveness import main as adaptive_main

        return int(adaptive_main(rest))
    if command == "rebuild-docs":
        # Both generators run on import and rewrite their document in place.
        import importlib

        importlib.import_module("swarm_squad_ep2.research.build_stage6_spec")
        importlib.import_module("swarm_squad_ep2.research.build_report")
        print("regenerated docs/research/integration_spec.md and literature_matrix.md")
        return 0
    raise SystemExit(f"unknown research command {command!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarm-squad-ep2",
        description="Swarm Squad Ep2 - The Digital Dialogue. One reasoning agent per vehicle.",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    research_parser = sub.add_parser(
        "research", help="Paper harness: demo, redteam, rebuild-docs."
    )
    research_parser.add_argument("research_args", nargs=argparse.REMAINDER)
    research_parser.set_defaults(func=_run_research)

    detach_help = (
        "Start the services in their own sessions, log to .swarm-squad/, record pids "
        "and return; manage them with `status` and `stop`."
    )

    gui_parser = sub.add_parser(
        "gui", help="Launch the Ep2 dashboard and simulation API."
    )
    gui_parser.add_argument("--no-monitor", action="store_true")
    gui_parser.add_argument("--detach", action="store_true", help=detach_help)
    gui_parser.set_defaults(func=_run_gui)

    services_parser = sub.add_parser(
        "services", help="Launch only selected service(s)."
    )
    services_parser.add_argument("--simulation-only", action="store_true")
    services_parser.add_argument("--gui-only", action="store_true")
    services_parser.add_argument("--no-monitor", action="store_true")
    services_parser.add_argument("--detach", action="store_true", help=detach_help)
    services_parser.set_defaults(func=_run_services)

    stop_parser = sub.add_parser("stop", help="Stop services started with --detach.")
    stop_parser.set_defaults(func=_run_stop)

    status_parser = sub.add_parser(
        "status", help="Show services started with --detach (exit 0 when all are up)."
    )
    status_parser.set_defaults(func=_run_status)

    demo_parser = sub.add_parser("demo", help="Headless run of one arm.")
    demo_parser.add_argument("--n", type=int, default=5)
    demo_parser.add_argument(
        "--arm",
        default="distributed",
        choices=["baseline", "distributed", "centralised"],
    )
    demo_parser.add_argument("--steps", type=int, default=400)
    demo_parser.add_argument("--seed", type=int, default=0)
    demo_parser.add_argument("--f", type=int, default=1, dest="F")
    demo_parser.add_argument("--byzantine", nargs="*", default=[])
    demo_parser.add_argument("--attack", default="edge_collude")
    demo_parser.add_argument(
        "--sep-mode", default="worstcase", choices=["static", "worstcase", "reported"]
    )
    demo_parser.add_argument("--no-jamming", action="store_true")
    demo_parser.add_argument("--zone-radius", type=float, default=40.0)
    demo_parser.set_defaults(func=_run_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "func", None)
    if handler is None:
        args.no_monitor = False
        return _run_gui(args)
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
