"""Opt-in typed atomic statistics; legacy results and APIs are untouched.

The interval remains the historical clipped normal approximation, explicitly
named here. This module does not establish causal validity or data admission.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist

from src.knowledge.evolution import AtomicProposition

INTERVAL_METHOD = 'clipped_normal_approximation_v1'
MAX_EXACT_COUNT = 2**53 - 1


def count(value, name, *, positive=False):
    if type(value) is not int or not (int(positive) <= value <= MAX_EXACT_COUNT):
        raise ValueError(f'{name} must be an exact bounded integer')
    return value


def number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f'{name} must be a finite number, not bool')
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f'{name} must be finite and nonnegative')
    return result


def observation(value):
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is str and value == 'bottom':
        return value
    raise ValueError('observation must be strict int0/int1 or literal bottom')


def identifier(value, name):
    if type(value) is not str or not value or len(value) > 256 or any(ord(c) < 32 for c in value):
        raise ValueError(f'{name} must be a bounded nonempty identifier')
    return value


def validate_statistics(config):
    fields = {'n_min', 'alpha_0', 'beta_0', 'confidence', 'tau_confirm',
              'tau_reject', 'interval_method'}
    if type(config) is not dict or set(config) != fields:
        raise ValueError('complete exact v2 statistical configuration required')
    count(config['n_min'], 'n_min', positive=True)
    alpha = number(config['alpha_0'], 'alpha_0', positive=True)
    beta = number(config['beta_0'], 'beta_0', positive=True)
    if not math.isfinite(alpha + beta):
        raise ValueError('finite prior mass required')
    confidence = number(config['confidence'], 'confidence', positive=True)
    confirm = number(config['tau_confirm'], 'tau_confirm')
    reject = number(config['tau_reject'], 'tau_reject')
    if not (confidence < 1 and 0 <= reject < confirm <= 1):
        raise ValueError('confidence/confirmation thresholds outside declared ranges')
    if config['interval_method'] != INTERVAL_METHOD:
        raise ValueError('changing interval methods requires a separately versioned protocol')


@dataclass
class AtomicPropositionV2(AtomicProposition):
    def __post_init__(self):
        identifier(self.proposition_id, 'proposition_id')
        number(self.alpha_0, 'alpha_0', positive=True)
        number(self.beta_0, 'beta_0', positive=True)
        if not math.isfinite(self.alpha_0 + self.beta_0):
            raise ValueError('finite prior mass required')
        count(self.support, 'support')
        count(self.counterevidence, 'counterevidence')
        count(self.support + self.counterevidence, 'effective_n')
        if type(self.status) is not str or self.status not in {'candidate', 'testing', 'confirmed', 'rejected'}:
            raise ValueError('unknown atomic state')

    def interval(self, confidence=.95):
        self.__post_init__()
        confidence = number(confidence, 'confidence', positive=True)
        if confidence >= 1:
            raise ValueError('confidence must be below1')
        n = self.support + self.counterevidence
        total = self.alpha_0 + self.beta_0 + n
        if not math.isfinite(total):
            raise ValueError('finite posterior mass required')
        mean = (self.alpha_0 + self.support) / total
        # Lower-tail form avoids rounding (1+confidence)/2 to exactly1.
        z = -NormalDist().inv_cdf((1 - confidence) / 2)
        half = z * (max(mean * (1-mean), 1e-12) / total) ** .5
        return dict(lower=max(0., mean-half), upper=min(1., mean+half),
                    mean=mean, n=n, status=self.status, interval_method=INTERVAL_METHOD)

    def update(self, value, n_min, tau_confirm, tau_reject, confidence=.95):
        value = observation(value)
        config = dict(n_min=n_min, alpha_0=self.alpha_0, beta_0=self.beta_0,
                      confidence=confidence, tau_confirm=tau_confirm,
                      tau_reject=tau_reject, interval_method=INTERVAL_METHOD)
        validate_statistics(config)
        self.__post_init__()
        prior = self.status
        if value == 'bottom':
            return dict(self.interval(confidence), prior_status=prior)
        count(self.support + self.counterevidence + 1, 'effective_n')
        self.support += int(value == 1)
        self.counterevidence += int(value == 0)
        result = self.interval(confidence)
        if result['n'] >= n_min and result['upper'] <= tau_reject:
            self.status = 'rejected'
        elif result['n'] >= n_min and result['lower'] >= tau_confirm:
            self.status = 'confirmed'
        elif prior == 'confirmed':
            self.status = 'confirmed'
        else:
            self.status = 'testing'
        return dict(result, status=self.status, prior_status=prior)
