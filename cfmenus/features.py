"""Feature encoding, feasible modifications and modification costs, all fitted on training data."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd


MISSING_TOKEN = "__MISSING__"


def _missing(value):
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        return value == MISSING_TOKEN
    result = pd.isna(value)
    return bool(result) if np.isscalar(result) else False


def _native(value):
    if _missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _token(value):
    if _missing(value):
        return MISSING_TOKEN
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean predictor codes are not supported")
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError("Nonfinite predictor values are not supported")
        return str(int(value)) if float(value).is_integer() else str(float(value))
    if isinstance(value, str):
        return value
    raise ValueError(f"Unsupported categorical value type: {type(value).__name__}")


def _token_key(token):
    if token == MISSING_TOKEN:
        return (2, "")
    try:
        numeric = Decimal(token)
        if numeric.is_finite():
            return (0, numeric, token)
    except InvalidOperation:
        pass
    return (1, token)


def _same(left, right):
    if _missing(left) or _missing(right):
        return _missing(left) and _missing(right)
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return False
    return bool(left == right)


def _feature_schema(spec, frame):
    groups = {name: list(spec.get(name, [])) for name in ("numerical", "ordered", "nominal")}
    configured = [name for values in groups.values() for name in values]
    if not configured or len(configured) != len(set(configured)):
        raise ValueError("Feature type lists must be nonempty in total and disjoint")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate DataFrame column names are not permitted")
    missing = set(configured).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing retained features: {sorted(missing)}")
    order = list(spec.get("feature_order", [name for name in frame.columns if name in configured]))
    if len(order) != len(configured) or set(order) != set(configured):
        raise ValueError("feature_order must list every retained feature exactly once")
    return order, groups


def _check_frame(frame, features):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("A pandas DataFrame is required")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate DataFrame column names are not permitted")
    missing = set(features).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing retained features: {sorted(missing)}")


def _numeric_array(series):
    values = []
    for value in series:
        if _missing(value):
            values.append(np.nan)
        elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite numerical value in {series.name}")
            values.append(float(value))
        else:
            raise ValueError(f"Non-numeric raw value in {series.name}: {value!r}")
    return np.asarray(values, dtype=np.float64)


def _documented(spec, feature):
    supplied = spec.get("documented_categories", {}).get(feature)
    if supplied is not None:
        return list(supplied.keys()) if isinstance(supplied, Mapping) else list(supplied)
    if feature == "education-num" and int(spec.get("id", 0)) == 2:
        return list(range(1, 17))
    if feature == "sparkont" and int(spec.get("id", 0)) == 573:
        return list(range(1, 6))
    return None


class Preprocessor:
    """Fit numerical medians and complete categorical vocabularies on one split.

    Encoded numerical columns precede all categorical blocks, and source-feature order is preserved within each block. Raw
    numerical columns remain in their source units. Category tokens are ordered
    numerically when they encode numbers, lexicographically otherwise, with
    missingness last.
    Calling transform never modifies fitted statistics or category vocabularies.
    """

    def __init__(self, dataset_spec: dict):
        self.dataset_spec = deepcopy(dataset_spec)

    def fit(self, frame):
        if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
            raise ValueError("A nonempty fitting DataFrame is required")
        self.feature_order_, groups = _feature_schema(self.dataset_spec, frame)
        self.numerical_ = [f for f in self.feature_order_ if f in groups["numerical"]]
        self.categorical_ = [f for f in self.feature_order_ if f not in self.numerical_]
        self.n_fit_rows_ = len(frame)
        self.medians_ = {}
        self.excluded_numeric_ = []
        self.categories_ = {}
        self.feature_slices_ = {}
        self.feature_names_ = []
        for feature in self.numerical_:
            values = _numeric_array(frame[feature])
            observed = values[~np.isnan(values)]
            if not len(observed):
                self.excluded_numeric_.append(feature)
            else:
                self.medians_[feature] = float(np.median(observed))
        self.encoded_feature_order_ = [feature for feature in self.numerical_
                                       if feature not in self.excluded_numeric_] + self.categorical_
        for feature in self.encoded_feature_order_:
            start = len(self.feature_names_)
            if feature in self.numerical_:
                self.feature_names_.append(feature)
            else:
                tokens = [_token(value) for value in frame[feature]]
                self.categories_[feature] = sorted(set(tokens), key=_token_key)
                self.feature_names_.extend(f"{feature}={token}" for token in self.categories_[feature])
            self.feature_slices_[feature] = [start, len(self.feature_names_)]
        self.n_features_out_ = len(self.feature_names_)
        self._fitted = True
        return self

    def _require_fit(self):
        if not getattr(self, "_fitted", False):
            raise RuntimeError("Preprocessor must be fitted first")

    def transform(self, frame):
        self._require_fit()
        _check_frame(frame, self.feature_order_)
        encoded = np.zeros((len(frame), self.n_features_out_), dtype=np.float64)
        for feature in self.encoded_feature_order_:
            start, _ = self.feature_slices_[feature]
            if feature in self.numerical_:
                values = _numeric_array(frame[feature])
                encoded[:, start] = np.where(np.isnan(values), self.medians_[feature], values)
                continue
            positions = {value: offset for offset, value in enumerate(self.categories_[feature])}
            for row, value in enumerate(frame[feature]):
                offset = positions.get(_token(value))
                if offset is not None:  # a category not seen in fitting keeps an all-zero block
                    encoded[row, start + offset] = 1.0
        return encoded

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)

    def get_feature_names_out(self):
        self._require_fit()
        return np.asarray(self.feature_names_, dtype=object)


class ActionSpace:
    """Training supports, feasibility and unit-weight raw-feature costs.

    Feasibility permits any integer within a mutable numerical field's fitted
    bounds. ``alternatives`` exposes only unique observed replacements, as
    required by the candidate search. Unchanged out-of-bound or unknown
    factual coordinates remain legal; no clipping or imputation is performed.
    """

    def __init__(self, dataset_spec: dict):
        self.dataset_spec = deepcopy(dataset_spec)

    def fit(self, training_frame):
        if not isinstance(training_frame, pd.DataFrame) or len(training_frame) == 0:
            raise ValueError("A nonempty fitting DataFrame is required")
        self.feature_order_, groups = _feature_schema(self.dataset_spec, training_frame)
        self.n_fit_rows_ = len(training_frame)
        self.feature_types_ = {f: kind for kind, fields in groups.items() for f in fields}
        self.mutable_ = dict(self.dataset_spec.get("mutable", {}))
        if set(self.mutable_).difference(self.feature_order_):
            raise ValueError("Mutable fields must be retained predictors")
        self.support_, self.rules_ = {}, {}
        for feature in self.feature_order_:
            kind = self.feature_types_[feature]
            rule = {"type": kind, "direction": self.mutable_.get(feature), "fixed_reason": None}
            unknown = list(self.dataset_spec.get("factual_unknown_freezes", {}).get(feature, []))
            if int(self.dataset_spec.get("id", 0)) == 573 and feature == "sparkont":
                unknown = [1] + unknown
            rule["unknown_tokens"] = sorted({_token(value) for value in unknown}, key=_token_key)
            if kind == "numerical":
                values = _numeric_array(training_frame[feature])
                observed = values[~np.isnan(values)]
                if len(observed) and np.any(observed != np.floor(observed)):
                    raise ValueError(f"The raw numerical feature {feature} must be integer-valued")
                support = [int(value) for value in np.unique(observed)]
                if support:
                    lower, upper = support[0], support[-1]
                    q25, q75 = np.quantile(observed, [0.25, 0.75], method="linear")
                    iqr = float(q75 - q25)
                    scale = iqr if iqr > 0 else float(upper - lower) if upper > lower else 1.0
                    reason = "constant_numeric" if lower == upper else None
                    scale_source = "IQR" if iqr > 0 else "range" if upper > lower else "constant_convention"
                else:
                    lower = upper = iqr = None
                    scale, reason, scale_source = 1.0, "all_missing_numeric", "all_missing_convention"
                rule.update(lower=lower, upper=upper, iqr=iqr, scale=scale,
                            scale_source=scale_source, integer=True, fixed_reason=reason)
            else:
                observed = {}
                for value in training_frame[feature]:
                    if not _missing(value):
                        observed.setdefault(_token(value), _native(value))
                documented = _documented(self.dataset_spec, feature)
                if documented is None and feature in self.mutable_:
                    raise ValueError(f"Mutable category {feature} requires documented_categories")
                documented_map = None if documented is None else {_token(value): _native(value) for value in documented}
                usable_tokens = [token for token in observed if token not in rule["unknown_tokens"]
                                 and (documented_map is None or token in documented_map)]
                support = [observed[token] for token in sorted(usable_tokens, key=_token_key)]
                rule["documented_tokens"] = None if documented_map is None else sorted(documented_map, key=_token_key)
                rule["observed_tokens"] = sorted(observed, key=_token_key)
                if len(support) < 2:
                    rule["fixed_reason"] = "fewer_than_two_usable_categories"
                if kind == "ordered" and feature in self.mutable_:
                    ranks = [token for token in sorted(documented_map, key=_token_key)
                             if token not in rule["unknown_tokens"] and token != MISSING_TOKEN]
                    expected = int(self.dataset_spec.get("ordinal_cost_levels", {}).get(feature, len(ranks)))
                    if expected != len(ranks) or expected < 2:
                        raise ValueError(f"Inconsistent documented ordinal level count for {feature}")
                    rule["ordinal_ranks"] = {token: rank for rank, token in enumerate(ranks)}
                    rule["ordinal_denominator"] = expected - 1
            if feature not in self.mutable_:
                rule["fixed_reason"] = "immutable"
            elif rule["direction"] not in ("either_direction", "nondecreasing", "nonincreasing",
                                            "nondecreasing_known_codes_2_to_5"):
                raise ValueError(f"Unrecognized direction for {feature}: {rule['direction']}")
            self.support_[feature], self.rules_[feature] = support, rule
        self._fitted = True
        return self

    def _require_fit(self):
        if not getattr(self, "_fitted", False):
            raise RuntimeError("ActionSpace must be fitted first")

    def _profile(self, values):
        try:
            profile = dict(values)
        except (TypeError, ValueError) as exc:
            raise ValueError("Profiles must be mappings of retained features") from exc
        missing = set(self.feature_order_).difference(profile)
        if missing:
            raise ValueError(f"Profile is missing retained features: {sorted(missing)}")
        return profile

    def _fixed_for_factual(self, feature, value):
        rule = self.rules_[feature]
        if rule["fixed_reason"] is not None or _missing(value):
            return True
        token = _token(value)
        if token in rule["unknown_tokens"]:
            return True
        if rule["type"] != "numerical":
            documented = rule["documented_tokens"]
            if documented is not None and token not in documented:
                return True
        return False

    def _allowed_change(self, feature, factual, replacement):
        rule = self.rules_[feature]
        if self._fixed_for_factual(feature, factual) or _missing(replacement):
            return False
        if rule["type"] == "numerical":
            if (not isinstance(replacement, Real) or isinstance(replacement, (bool, np.bool_))
                    or not math.isfinite(replacement) or not float(replacement).is_integer()):
                return False
            if not rule["lower"] <= replacement <= rule["upper"]:
                return False
            old, new = factual, replacement
        else:
            if not any(_same(replacement, value) for value in self.support_[feature]):
                return False
            if rule["type"] == "ordered":
                old = rule["ordinal_ranks"][_token(factual)]
                new = rule["ordinal_ranks"][_token(replacement)]
            else:
                old, new = factual, replacement
        if rule["direction"] in ("nondecreasing", "nondecreasing_known_codes_2_to_5"):
            return new >= old
        if rule["direction"] == "nonincreasing":
            return new <= old
        return True

    def is_feasible(self, factual, candidate):
        self._require_fit()
        try:
            factual, candidate = self._profile(factual), self._profile(candidate)
            return all(_same(factual[f], candidate[f]) or self._allowed_change(f, factual[f], candidate[f])
                       for f in self.feature_order_)
        except (ValueError, TypeError, KeyError, OverflowError):
            return False

    def changed_features(self, factual, candidate):
        self._require_fit()
        factual, candidate = self._profile(factual), self._profile(candidate)
        return [f for f in self.feature_order_ if not _same(factual[f], candidate[f])]

    def cost(self, factual, candidate):
        self._require_fit()
        if not self.is_feasible(factual, candidate):
            raise ValueError("Modification cost is defined only for feasible complete profiles")
        total = 0.0
        for feature in self.changed_features(factual, candidate):
            rule = self.rules_[feature]
            if rule["type"] == "numerical":
                total += abs(float(candidate[feature]) - float(factual[feature])) / rule["scale"]
            elif rule["type"] == "ordered":
                rank = rule["ordinal_ranks"]
                total += abs(rank[_token(candidate[feature])] - rank[_token(factual[feature])]) / rule["ordinal_denominator"]
            else:
                total += 1.0
        return float(total)

    def alternatives(self, factual):
        self._require_fit()
        factual = self._profile(factual)
        result = {}
        for feature in self.feature_order_:
            if self._fixed_for_factual(feature, factual[feature]):
                continue
            values = [value for value in self.support_[feature]
                      if not _same(factual[feature], value)
                      and self._allowed_change(feature, factual[feature], value)]
            if values:
                result[feature] = values
        return result
