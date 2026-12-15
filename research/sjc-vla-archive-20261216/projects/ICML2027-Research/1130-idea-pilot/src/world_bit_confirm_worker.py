"""Strict Boolean-only worker for the preregistered fixed-order confirmation."""

import argparse
import json
import sys

from world_bit_transport import model, policy


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("strategy", choices=("independent_fixed", "shared_fixed"))
    mode = args.parse_args().strategy
    packet = json.loads(sys.stdin.readline())
    if set(packet) != {"local_xy_yaw", "intervention_speeds_m_s", "route_success_excluded"}:
        raise ValueError("Only the frozen public packet is accepted")
    states = model(packet["local_xy_yaw"], packet["intervention_speeds_m_s"])

    def ask(w, a):
        print(json.dumps({"ask": [w, a]}), flush=True)
        response = json.loads(sys.stdin.readline())
        if response is not None and type(response) is not bool:
            raise ValueError("Native oracle must return only a Boolean or a refusal")
        return response

    result = policy(states, packet["route_success_excluded"], ask, shared=mode == "shared_fixed", ordering="fixed")
    print(json.dumps({"result": result}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
