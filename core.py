import jittor as jt
import numpy as np
import scipy.stats as stats
from scipy.stats import norm
from math import ceil
from statsmodels.stats.proportion import proportion_confint


class Smooth(object):
    """A smoothed classifier g"""

    ABSTAIN = -1

    def __init__(self, base_classifier: jt.nn.Module, num_classes: int, sigma: float):
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma

    def certify(self, x: jt.Var, n0: int, n: int, alpha: float, batch_size: int) -> (int, float):
        """Monte Carlo algorithm for certifying that g's prediction around x is constant
        within some L2 radius.

        :param x: the input [channel x height x width]
        :param n0: number of MC samples for selection
        :param n: number of MC samples for estimation
        :param alpha: failure probability
        :param batch_size: batch size for base classifier
        :return: (predicted class, certified radius)
        """
        self.base_classifier.eval()

        # Selection step
        counts_selection = self._sample_noise(x, n0, batch_size)
        cAHat = counts_selection.argmax().item()

        # Estimation step
        counts_estimation = self._sample_noise(x, n, batch_size)
        nA = counts_estimation[cAHat].item()
        pABar = self._lower_confidence_bound(nA, n, alpha)

        if pABar < 0.5:
            return Smooth.ABSTAIN, 0.0
        else:
            radius = self.sigma * norm.ppf(pABar)
            return cAHat, radius

    def predict(self, x: jt.Var, n: int, alpha: float, batch_size: int) -> int:
        """Monte Carlo algorithm for evaluating the prediction of g at x."""
        self.base_classifier.eval()
        counts = self._sample_noise(x, n, batch_size)
        top2 = counts.argsort()[::-1][:2]
        count1 = counts[top2[0]]
        count2 = counts[top2[1]]

        binom_test_result = stats.binomtest(count1, count1 + count2, p=0.5)
        p_value = binom_test_result.pvalue if hasattr(binom_test_result, 'pvalue') else binom_test_result

        if p_value > alpha:
            return Smooth.ABSTAIN
        else:
            return top2[0]

    def _sample_noise(self, x: jt.Var, num: int, batch_size) -> np.ndarray:
        """Sample the base classifier's prediction under noisy corruptions of x.

        :param x: the input [channel x height x width] (3D jt.Var)
        :param num: number of samples to collect
        :param batch_size: batch size for prediction
        :return: ndarray[int] of length num_classes with per-class counts
        """
        with jt.no_grad():
            counts = np.zeros(self.num_classes, dtype=int)

            remaining = num
            while remaining > 0:
                this_batch_size = min(batch_size, remaining)
                remaining -= this_batch_size

                # x: [C, H, W] -> [1, C, H, W] -> [batch, C, H, W]
                batch = x.unsqueeze(0).expand([this_batch_size] + list(x.shape))

                # Add Gaussian noise
                noise = jt.randn(batch.shape) * self.sigma
                noisy_batch = batch + noise

                # Forward pass
                outputs = self.base_classifier(noisy_batch)

                # Get predictions (use numpy for safety, avoids Jittor argmax issues)
                predictions = outputs.numpy().argmax(axis=1)

                # Count
                counts += self._count_arr(predictions, self.num_classes)

            return counts

    def _count_arr(self, arr: np.ndarray, length: int) -> np.ndarray:
        counts = np.zeros(length, dtype=int)
        for idx in arr:
            counts[idx] += 1
        return counts

    def _lower_confidence_bound(self, NA: int, N: int, alpha: float) -> float:
        """(1 - alpha) lower confidence bound on a Bernoulli proportion (Clopper-Pearson)."""
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]
