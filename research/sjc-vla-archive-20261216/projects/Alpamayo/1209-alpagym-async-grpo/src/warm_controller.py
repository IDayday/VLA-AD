"""Retain one compiled nonlinear MPC between sessions on a controller lane."""

import logging
import runpy

import numpy as np
from alpasim_controller import system_manager
from alpasim_controller.mpc_impl import NonlinearMPC
from alpasim_controller.system import System


class ReusableControllerSystems(system_manager.SystemManager):
    def __init__(self, log_dir, controller_config):
        super().__init__(log_dir, controller_config)
        self._available = None

    def _create_system(self, session_uuid, state):
        if self._available is None:
            return super()._create_system(session_uuid, state)
        controller, self._available = self._available, None
        system = System(log_file=f'{self._log_dir}/alpasim_controller_{session_uuid}.csv',
                        initial_state_grpc=state, controller=controller)
        self._sessions[session_uuid] = system
        return system

    def close_session(self, request):
        system = self._sessions.get(request.session_uuid)
        response = super().close_session(request)
        if system is None or self._available is not None:
            return response
        controller = system._controller
        if type(controller) is not NonlinearMPC or controller._mpc is None:
            return response
        # Retain the CasADi problem and compiled solver. Drop the previous
        # session's numerical warm start, reference poses, and optimizer log.
        try:
            controller.reset_warm_start()
            controller._mpc.reset_history()
        except (RuntimeError, ValueError):
            logging.getLogger(__name__).exception('Could not reset compiled controller')
            return response
        controller._current_reference = None
        controller._first_reference_pose_vec3 = np.zeros(3)
        controller._first_reference_pose_yaw = 0.
        self._available = controller
        return response


if __name__ == '__main__':
    system_manager.SystemManager = ReusableControllerSystems
    runpy.run_module('alpasim_controller.server', run_name='__main__', alter_sys=True)
