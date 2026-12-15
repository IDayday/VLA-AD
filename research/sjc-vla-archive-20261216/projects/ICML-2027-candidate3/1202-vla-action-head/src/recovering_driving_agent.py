"""Run the frozen streaming VLA with an observable fallback after a state-store interruption."""
from standard_driving_agent import FourFrameDrivingAgent
from streaming_driving_agent import StreamingDrivingAgent


class RecoveringDrivingAgent(StreamingDrivingAgent):
    def __init__(self,device="cuda:0",beta=.01,recovery="reconstruct",head_rows=16,runtime=None):
        if recovery not in ("base","reconstruct"):
            raise ValueError("Choose the current base or the four-frame reconstruction")
        super().__init__(device=device,beta=beta,head_rows=head_rows,runtime=runtime)
        self.recovery=recovery
        self._interrupted=False

    def get_sensor_config(self):
        return FourFrameDrivingAgent.get_sensor_config(self)

    def reset(self):
        """Begin an independent scene or branch at the common base action."""
        super().reset()
        self._interrupted=False

    def discard_memory(self):
        """The caller has lost the previous action inside an ongoing stream."""
        self.previous_action=None
        self._interrupted=True

    def command(self,agent_input):
        if self._interrupted and self.recovery=="reconstruct":
            return FourFrameDrivingAgent.command(self,agent_input)
        return super().command(agent_input)

    def compute_trajectory(self,agent_input):
        trajectory=super().compute_trajectory(agent_input)
        self._interrupted=False
        return trajectory
