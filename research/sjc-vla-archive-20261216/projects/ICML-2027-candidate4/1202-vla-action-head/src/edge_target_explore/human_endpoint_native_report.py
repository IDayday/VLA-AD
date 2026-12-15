"""Read the frozen endpoint experiment with the official NAVTEST receipt validator."""

from anchor_explore import validated_score
import human_endpoint_control as endpoint


if __name__ == "__main__":
    endpoint.validated_score = validated_score
    endpoint.report()
