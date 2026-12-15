"""Pre-quality numerical caps. Native repeat error is measured, not assumed."""
CAPS=dict(loss_max_abs=0.002,gradient_relative_L2=0.01,gradient_max_abs_over_global_max=0.02,
          clipped_norm_relative=0.01,updated_parameter_max_abs=0.00002,
          Adam_first_moment_relative_L2=0.01,Adam_second_moment_relative_L2=0.02)
FLOORS=dict(loss_max_abs=0.0001,gradient_relative_L2=0.002,gradient_max_abs_over_global_max=0.005,
            clipped_norm_relative=0.002,updated_parameter_max_abs=0.000002,
            Adam_first_moment_relative_L2=0.002,Adam_second_moment_relative_L2=0.005)
def limits(repeat):
    return {k:min(v,max(FLOORS[k],10*repeat[k])) for k,v in CAPS.items()}
