"""Use the team NuRec 26.10 RPC namespace with NavSafe's generated stubs."""


class TeamNuRecChannel:
    def __init__(self, channel):
        self.channel = channel

    def unary_unary(self, method, *args, **kwargs):
        legacy_service = '/nre.grpc.protos.sensorsim.SensorsimService/'
        if not method.startswith(legacy_service):
            raise ValueError(f'Unexpected NavSafe NuRec RPC path: {method}')
        native_method = method.replace(legacy_service,
                                       '/nurec.grpc.protos.sensorsim.SensorsimService/', 1)
        return self.channel.unary_unary(native_method, *args, **kwargs)
