import time
import mido


def main():
    print("=== MIDI INPUT PORTS ===")
    for port_name in mido.get_input_names():
        print(" ", port_name)

    print("\n=== MIDI OUTPUT PORTS ===")
    for port_name in mido.get_output_names():
        print(" ", port_name)

    out_name = None
    for port_name in mido.get_output_names():
        if "IAC" in port_name:
            out_name = port_name
            break

    if out_name is None:
        raise RuntimeError("IAC not found. Check Audio MIDI Setup.")

    print("\nUsing MIDI OUT:", out_name)
    out_port = mido.open_output(out_name)

    out_port.send(mido.Message("note_on", note=60, velocity=90))
    time.sleep(0.3)
    out_port.send(mido.Message("note_off", note=60, velocity=0))

    print("Done")


if __name__ == "__main__":
    main()