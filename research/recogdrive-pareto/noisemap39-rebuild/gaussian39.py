"""Full joint Gaussian density with a fixed low-rank control covariance.

Woodbury algebra avoids requiring a device Cholesky kernel. The small constant
Gram matrix is formed on CPU, without changing the declared covariance law.
"""
import math

import numpy as np
import torch

from flow39 import coherent_basis


class ControlCovariance:
    def __init__(self, device, *, eta=.1, correlation=4., harmonics=2):
        cpu = coherent_basis(40, 2, harmonics=harmonics).numpy()
        gram = np.eye(cpu.shape[1]) + correlation * cpu.astype(np.float64).T @ cpu.astype(np.float64)
        self.basis = torch.from_numpy(cpu).to(device)
        self.inverse = torch.from_numpy(np.linalg.inv(gram).astype(np.float32)).to(device)
        self.logdet = float(np.linalg.slogdet(gram)[1])
        self.eta, self.correlation = eta, correlation
        self.dimension, self.rank = cpu.shape
        self.normalization = 1 + correlation * self.rank / self.dimension

    def law(self, x, velocity, time, dt=.1):
        with torch.autocast(x.device.type, enabled=False):
            flat, value = x.flatten(1).float(), velocity.flatten(1).float()
            residual = time * value - flat
            correction = (residual + self.correlation * (residual @ self.basis) @ self.basis.T) / self.normalization
            mean = flat + dt * (value + self.eta * correction)
            variance = 2 * self.eta * (1 - time) * dt / self.normalization
        return JointGaussian(mean, variance, self)


class JointGaussian:
    def __init__(self, mean, variance, covariance):
        self.loc, self.variance, self.covariance = mean, variance, covariance

    def quadratic(self, delta):
        cov = self.covariance
        with torch.autocast(delta.device.type, enabled=False):
            delta = delta.float()
            projection = delta @ cov.basis
            return (delta.square().sum(-1) - cov.correlation *
                    ((projection @ cov.inverse) * projection).sum(-1)) / self.variance

    def log_prob(self, value):
        cov = self.covariance
        normalization = cov.dimension * math.log(2 * math.pi * self.variance) + cov.logdet
        return -.5 * (normalization + self.quadratic(value.flatten(1).float() - self.loc))

    def sample(self, generator):
        cov = self.covariance
        with torch.autocast(self.loc.device.type, enabled=False):
            white = torch.randn(self.loc.shape, device=self.loc.device, generator=generator)
            low_rank = torch.randn((len(self.loc), cov.rank), device=self.loc.device, generator=generator)
            sample = self.loc + math.sqrt(self.variance) * (
                white + math.sqrt(cov.correlation) * low_rank @ cov.basis.T)
        return sample.reshape(-1, 40, 2), self.log_prob(sample)

    def reference_kl(self, reference_mean):
        """KL to a reference with the SAME fixed covariance, at collected states."""
        return .5 * self.quadratic(self.loc - reference_mean)
