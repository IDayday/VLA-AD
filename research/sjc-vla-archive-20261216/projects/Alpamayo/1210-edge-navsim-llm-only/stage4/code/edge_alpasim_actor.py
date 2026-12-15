"""Serve the selected epoch-4 Edge policy in the team AlpaSim runtime."""

import os

from native_agent import B4, load_module, native_agent


def main():
    driver = load_module("batch4_alpasim_driver", B4 / "selection/alpasim/driver.py")
    if os.environ["SFT_BENCHMARK_VARIANT"] == "coc":
        native = native_agent()

        class CoCModel(native.NativeModel):
            def sample_trajectories_from_data(self, data, **kwargs):
                return super().sample_trajectories_from_data(
                    data, generate_cot=True, max_generation_length=native.MAX_GENERATION_LENGTH, **kwargs)

        driver.TrainableAlpamayo2Edge = CoCModel
        driver.OPTIONS = native.PREPROCESS_PROMPT
    driver.main()


if __name__ == "__main__":
    main()
