import time
import threading
from typing import Callable, Optional

import mido


def list_ports() -> None:
    """
    Print every MIDI port macOS currently sees.

    Run this first if the bot cannot find a port - the names here are what
    IN_PORT_HINT / OUT_PORT_HINT are matched against.
    """
    print("MIDI inputs:")
    for name in mido.get_input_names():
        print(f"  {name}")

    print("MIDI outputs:")
    for name in mido.get_output_names():
        print(f"  {name}")


def find_port(name_hint: str, is_input: bool) -> str:
    """
    Find the first MIDI port whose name contains name_hint.

    If is_input=True, search input ports.
    If is_input=False, search output ports.
    """
    ports = mido.get_input_names() if is_input else mido.get_output_names()

    for port_name in ports:
        if name_hint.lower() in port_name.lower():
            return port_name

    port_type = "input" if is_input else "output"
    raise RuntimeError(
        f"Could not find MIDI {port_type} port containing: {name_hint}\n"
        f"Available ports: {ports}"
    )


class MidiInputListener:
    """
    Opens a MIDI input port and calls a callback for every incoming MIDI message.
    Runs in a background thread.
    """

    def __init__(self, port_name: str, callback: Callable[[mido.Message], None]):
        self.port_name = port_name
        self.callback = callback
        self._stop_flag = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._stop_flag = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_flag = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self):
        with mido.open_input(self.port_name) as in_port:
            print(f"[MIDI IN] Listening on: {self.port_name}")

            while not self._stop_flag:
                for msg in in_port.iter_pending():
                    self.callback(msg)
                time.sleep(0.001)


class MidiOutputSender:
    """
    Opens a MIDI output port and provides simple helper methods to send notes.
    """

    def __init__(self, port_name: str):
        self.port_name = port_name
        self.out_port = mido.open_output(port_name)
        print(f"[MIDI OUT] Sending to: {self.port_name}")

    def send_message(self, msg: mido.Message):
        self.out_port.send(msg)

    def note_on(self, note: int, velocity: int = 90, channel: int = 0):
        self.out_port.send(mido.Message("note_on", note=note, velocity=velocity, channel=channel))

    def note_off(self, note: int, velocity: int = 0, channel: int = 0):
        self.out_port.send(mido.Message("note_off", note=note, velocity=velocity, channel=channel))

    def close(self):
        self.out_port.close()