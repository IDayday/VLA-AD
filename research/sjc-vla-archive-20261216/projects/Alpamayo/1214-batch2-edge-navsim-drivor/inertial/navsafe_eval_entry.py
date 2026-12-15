"""Load the trained planner policy registration before the official NavSafe evaluator."""

import runpy

from navsafe._vendor.nurec_grpc import sensorsim_pb2_grpc

import navsafe_policy


class NuRec26Channel:
    """Use NuRec 26.10's service name with the NavSafe message definitions."""

    def __init__(self, channel):
        self.channel = channel

    def unary_unary(self, method, *args, **kwargs):
        method = method.replace("/nre.grpc.protos.sensorsim.", "/nurec.grpc.protos.sensorsim.", 1)
        return self.channel.unary_unary(method, *args, **kwargs)


class NuRec26Stub(sensorsim_pb2_grpc.SensorsimServiceStub):
    def __init__(self, channel):
        super().__init__(NuRec26Channel(channel))


if __name__ == "__main__":
    sensorsim_pb2_grpc.SensorsimServiceStub = NuRec26Stub
    runpy.run_module("navsafe.cli.eval_entry", run_name="__main__")
