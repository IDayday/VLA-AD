"""Handle HUGSIM's undefined IDM distance with one point left on the route."""
from functools import wraps
from math import sqrt


def install():
    import torch
    from sim.utils.agent_controller import IDM, constant_tracking

    original = IDM.update
    events = []

    @wraps(original)
    def update(self, state, path, dt, neighbors):
        try:
            return original(self, state, path, dt, neighbors)
        except IndexError as error:
            if path is None or 'out of bounds for dimension with size 0' not in str(error):
                raise
            closest = int(torch.argmin(torch.linalg.vector_norm(path[:, :2] - state[:2], dim=1)))
            lookahead = path[closest+1:][:self.lookahead_path_length]
            if len(lookahead) != 1:
                raise
            endpoint = lookahead[0]
            lead = torch.linalg.vector_norm(neighbors[..., :2] - endpoint[:2], dim=-1) < self.lead_distance_threshold
            if not lead.any():
                raise

            next_state = constant_tracking(state, path, dt)
            distance = torch.linalg.vector_norm(endpoint[:2] - state[:2])
            if distance > state[3] * dt:
                traffic = neighbors[lead]
                speed = state[3]
                lead_speed = traffic[:, 3] * (traffic[:, 2] - endpoint[2]).cos()
                desired_gap = self.s0 + (speed*self.T + speed*(speed-lead_speed)/(2*sqrt(self.a*self.b))).clamp(min=0)
                acceleration = self.a * (1 - (speed/self.v0)**self.delta - (desired_gap/distance)**2)
                next_state[3] = (speed + acceleration.min()*dt).clamp(min=0)
            events.append(dict(route_points=len(path), endpoint_distance=float(distance)))
            return next_state

    IDM.update = update
    return events
