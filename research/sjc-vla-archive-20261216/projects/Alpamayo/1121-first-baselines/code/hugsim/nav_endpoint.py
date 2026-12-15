"""Restore the original command at the last point of a densified HUGSIM route."""


def install():
    from hugsim_env.envs import hug_sim

    densify = hug_sim.dense_cam_poses

    def with_terminal_command(camera_poses, commands):
        if len(camera_poses) != len(commands) or not len(commands):
            raise ValueError("Expected one original navigation command per HUGSIM route point")
        poses, dense_commands = densify(camera_poses, commands)
        if len(poses) != len(dense_commands) + 1:
            raise ValueError("Unexpected command alignment in the frozen HUGSIM densifier")
        return poses, [*dense_commands, commands[-1]]

    hug_sim.dense_cam_poses = with_terminal_command
