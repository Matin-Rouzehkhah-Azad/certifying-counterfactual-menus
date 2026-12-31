"""Risk summaries conditional on fixed menus; independent units are models.

Exact binomial limits apply to one binary event per independently drawn model.
For a fixed cohort, each model contributes one bounded average loss, so a
bounded-mean Chernoff interval remains valid under arbitrary within-model query dependence.
These intervals do not establish confidence conditional on certificate issuance.
"""
from __future__ import annotations
import math
from numbers import Integral
import numpy as np
from scipy.stats import beta
from scipy.optimize import brentq


def _confidence(value):
    if isinstance(value, bool) or not np.isfinite(value) or not 0 < value < 1:
        raise ValueError('confidence must lie in (0,1)')
    return float(value)


def exact_binomial_interval(failures, n, confidence=.95):
    """Two-sided Clopper-Pearson interval; undefined for zero trials."""
    confidence = _confidence(confidence)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in (failures, n)):
        raise ValueError('failures and n must be integer counts')
    if n < 1 or failures < 0 or failures > n:
        raise ValueError('Require 0 <= failures <= n and n >= 1')
    tail = (1-confidence)/2
    lower = 0. if failures == 0 else float(beta.ppf(tail, failures, n-failures+1))
    upper = 1. if failures == n else float(beta.ppf(1-tail, failures+1, n-failures))
    return lower, upper


def cohort_risk_interval(model_losses, confidence=.95):
    """Finite-sample KL-Chernoff interval for iid model losses in [0,1]."""
    confidence = _confidence(confidence)
    loss = np.asarray(model_losses, dtype=float)
    if loss.ndim != 1 or len(loss) == 0 or not np.isfinite(loss).all() or np.any((loss < 0) | (loss > 1)):
        raise ValueError('Require a nonempty finite vector of losses in [0,1]')
    return bounded_mean_interval(float(loss.mean()),len(loss),confidence)


def bounded_mean_interval(estimate,n,confidence=.95):
    """Invert n*kl(observed_mean, endpoint)=log(2/(1-confidence)).

    Convexity gives E exp(lambda Z)<=1-mu+mu exp(lambda) for Z in [0,1].
    Chernoff bounds for either tail and a union bound give simultaneous lower
    and upper coverage >=confidence without Bernoulli/query independence.
    """
    confidence=_confidence(confidence)
    if isinstance(n,bool) or not isinstance(n,Integral) or n<1 or not np.isfinite(estimate) or not 0<=estimate<=1:
        raise ValueError('Invalid bounded mean or sample size')
    x=float(estimate); target=math.log(2/(1-confidence))/n
    if x==0.: return 0., -math.expm1(-target)
    if x==1.: return math.exp(-target),1.
    def equation(q):
        if q==0 or q==1: return float('inf')
        return x*math.log(x/q)+(1-x)*math.log((1-x)/(1-q))-target
    lower=brentq(equation,0.,x,xtol=1e-14)
    upper=brentq(equation,x,1.,xtol=1e-14)
    return float(lower),float(upper)


def summarize_menu_failures(failure_matrix, confidence=.95):
    """Summarize models x fixed-issued-queries binary full-menu failures.

No issued queries gives undefined risk, not an observed zero. Each query's
menu must be fixed before evaluation independently of all evaluation models.
"""
    values = np.asarray(failure_matrix)
    if values.ndim != 2 or values.shape[0] < 1 or not np.isin(values, [0, 1]).all():
        raise ValueError('Require complete models x queries binary failures')
    models, issued = values.shape
    base = {'evaluation_models': models, 'issued_queries': issued,
            'confidence': _confidence(confidence), 'independent_unit': 'evaluation_model'}
    if issued == 0:
        return {**base, 'risk': None, 'lower': None, 'upper': None,
                'failure_count': 0, 'interval_method': 'undefined_no_issued_queries'}
    losses = values.mean(axis=1)
    if issued == 1:
        lower, upper = exact_binomial_interval(int(values.sum()), models, confidence)
        name = 'exact_Clopper_Pearson_single_query'
    else:
        lower, upper = cohort_risk_interval(losses, confidence)
        name = 'KL_Chernoff_iid_whole_model_cohort_mean'
    return {**base, 'risk': float(losses.mean()), 'lower': lower, 'upper': upper,
            'failure_count': int(values.sum()), 'interval_method': name}


def conservative_risk_interval(estimate, evaluation_models, issued_queries, confidence=.95):
    """Display-only valid interval when only the fixed-cohort mean is retained.

This reconstructs no raw predictions. CP requires one query and an exactly
    recoverable integer count; otherwise the bounded-mean Chernoff bound is used.
"""
    if issued_queries == 0: return None, None, 'undefined_no_issued_queries'
    if not np.isfinite(estimate) or not 0 <= estimate <= 1 or evaluation_models < 1:
        raise ValueError('Invalid saved risk summary')
    if issued_queries == 1:
        count = round(estimate*evaluation_models)
        if abs(count/evaluation_models-estimate) > 1e-9:
            raise ValueError('Single-query risk does not reconstruct an integer failure count')
        lo, hi = exact_binomial_interval(count, evaluation_models, confidence)
        return lo, hi, 'exact_Clopper_Pearson_single_query'
    lo,hi=bounded_mean_interval(estimate,evaluation_models,confidence)
    return lo,hi,'KL_Chernoff_iid_whole_model_cohort_mean'


def paired_difference_interval(direct_losses, rsc_losses, confidence=.95,
                               structurally_identical=False):
    """Model-paired increment in full-menu risk for nested RSC/DIRECT menus.

    Inputs are binary vectors for one fixed query, or models x fixed common
    issued queries matrices. Nesting makes each per-query increment Bernoulli;
    a model's cohort-average increment remains in [0,1]. Query observations
    are never treated as independent trials. ``structurally_identical`` must
    be established from the complete accepted profile-ID sets, not outcomes.
    Its exact-zero interval is an algebraic identity, not a sampling result.
    """
    confidence = _confidence(confidence)
    direct = np.asarray(direct_losses)
    rsc = np.asarray(rsc_losses)
    if direct.ndim == 1:
        direct = direct[:, None]
    if rsc.ndim == 1:
        rsc = rsc[:, None]
    if (direct.ndim != 2 or direct.shape != rsc.shape or direct.shape[0] < 1
            or not np.isin(direct, [0, 1]).all()
            or not np.isin(rsc, [0, 1]).all()):
        raise ValueError('Require paired binary models x common-issued-queries arrays')
    if not isinstance(structurally_identical, (bool, np.bool_)):
        raise ValueError('Structural equality must be an explicit boolean from profile IDs')
    delta = direct.astype(float) - rsc.astype(float)
    if np.any(delta < 0):
        raise ValueError('Nested full menus require DIRECT failures >= RSC failures')
    models, queries = direct.shape
    result = {'evaluation_models': models, 'issued_queries': queries,
              'confidence': confidence, 'independent_unit': 'evaluation_model',
              'structural_equality': bool(structurally_identical),
              'discordant_failures': int(delta.sum())}
    if queries == 0:
        return {**result, 'risk_difference': None, 'risk_ci_low': None,
                'risk_ci_high': None, 'interval_method': 'undefined_no_common_issued_queries'}
    if structurally_identical:
        if delta.any():
            raise ValueError('Identical accepted profile-ID sets must have identical menu failures')
        return {**result, 'risk_difference': 0., 'risk_ci_low': 0., 'risk_ci_high': 0.,
                'interval_method': 'exact_identity_of_accepted_profile_ID_sets'}
    if queries == 1:
        lo, hi = exact_binomial_interval(int(delta.sum()), models, confidence)
        method = 'exact_Clopper_Pearson_paired_single_query_increment'
    else:
        lo, hi = cohort_risk_interval(delta.mean(axis=1), confidence)
        method = 'KL_Chernoff_iid_whole_model_paired_cohort_increment'
    return {**result, 'risk_difference': float(delta.mean()),
            'risk_ci_low': lo, 'risk_ci_high': hi, 'interval_method': method}


def classify_interval(lower, upper, alpha=.05):
    """Classify a risk interval relative to the target."""
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('Target must lie in (0,1)')
    if lower is None and upper is None:
        return 'NA_ABSTENTION'
    if (lower is None or upper is None or not np.isfinite([lower, upper]).all()
            or not 0 <= lower <= upper <= 1):
        raise ValueError('Require two ordered finite interval endpoints in [0,1]')
    if upper <= alpha:
        return 'SUPPORTED_AT_OR_BELOW_TARGET'
    if lower > alpha:
        return 'SUPPORTED_ABOVE_TARGET'
    return 'UNRESOLVED'


def signed_paired_interval(second, first, structurally_identical=False):
    """Second-minus-first risk, paired by model on a fixed common cohort.

    Arbitrary arms are not nested: average increments lie in [-1,1].
    Map the whole-model loss to [0,1], bound its mean, then transform back.
    No query/model cell independence or selected-population inference.
    """
    a,b=np.asarray(second,dtype=float),np.asarray(first,dtype=float)
    if not isinstance(structurally_identical,(bool,np.bool_)):raise ValueError('Structural identity must be boolean')
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    if a.ndim!=2 or a.shape!=b.shape or len(a)==0 or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError('Require matching binary models x common-query arrays')
    if a.shape[1]==0:
        return {'risk_difference':None,'risk_ci_low':None,'risk_ci_high':None,'interval_method':'NA_NO_COMMON_RECIPIENTS'}
    delta=(a-b).mean(axis=1)
    if structurally_identical:
        if np.any(a!=b):raise ValueError('Identical menus cannot have different failures')
        return {'risk_difference':0.,'risk_ci_low':0.,'risk_ci_high':0.,'interval_method':'EXACT_MENU_IDENTITY'}
    lo,hi=cohort_risk_interval((delta+1)/2)
    return {'risk_difference':float(delta.mean()),'risk_ci_low':2*lo-1,'risk_ci_high':2*hi-1,
            'interval_method':'SIGNED_KL_WHOLE_MODEL_95'}
