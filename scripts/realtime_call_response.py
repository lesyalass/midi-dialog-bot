import argparse

from src.midi_io import list_ports
from src.realtime_bot import RealtimeCallResponseBot, IN_PORT_HINT, OUT_PORT_HINT


def main():
    parser = argparse.ArgumentParser(
        description="Play a phrase in Ableton, get a generated reply back."
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="print available MIDI ports and exit"
    )
    parser.add_argument(
        "--in-port",
        default=IN_PORT_HINT,
        help=f"substring of the input port name (default: {IN_PORT_HINT!r})"
    )
    parser.add_argument(
        "--out-port",
        default=OUT_PORT_HINT,
        help=f"substring of the output port name (default: {OUT_PORT_HINT!r})"
    )
    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return

    bot = RealtimeCallResponseBot(
        in_port_hint=args.in_port,
        out_port_hint=args.out_port,
    )
    bot.run()


if __name__ == "__main__":
    main()
