"""Persist actual feature preprocessing; report unverified deployment transitions.

A matching contract checks configuration, not numerical equivalence across runtimes.
Historical adapters remain readable and retain their stored decision parameters.
"""
import json
import math
import warnings


def hf_feature_contract(processor, backbone):
    return {"version": 1, "backend": "torch-fp32", "backbone": str(backbone),
            "preprocess": processor.image_processor.to_dict()}


def onnx_feature_contract(use_fp32, preprocess):
    if preprocess not in ("crop", "pad"):
        raise ValueError(f"Unsupported preprocessing mode: {preprocess}")
    return {"version": 1, "backend": "onnx-fp32" if use_fp32 else "onnx-int8",
            "preprocess": {"mode": preprocess, "size": 224, "resample": "PIL-bicubic",
                           "resize_rounding": "python-round" if preprocess == "crop" else "PIL-ImageOps.pad",
                           "padding": None if preprocess == "crop" else "median-top-bottom-16x16",
                           "mean": [0.48145466, 0.4578275, 0.40821073],
                           "std": [0.26862954, 0.26130258, 0.27577711], "rescale": 1 / 255}}


def check_feature_contract(weights, actual):
    """Warn rather than silently certify legacy or untested cross-backend use."""
    encoded = weights.get("feature_contract")
    if encoded is None:
        warnings.warn("Legacy adapter/cache has no feature contract; preprocessing compatibility is unverified", RuntimeWarning, stacklevel=2)
        return False
    expected = json.loads(str(encoded)) if not isinstance(encoded, dict) else encoded
    if expected.get("version") != 1:
        raise ValueError("Unsupported feature contract version")
    if expected != actual:
        warnings.warn("Feature contract mismatch: backend/backbone/preprocessing differ; validate embeddings and decisions before deployment", RuntimeWarning, stacklevel=2)
        return False
    return True


def resolve_inference_gamma(gamma_train, gamma_infer):
    """Keep legacy behavior while making the inherited inference adjustment visible."""
    if gamma_infer is None:
        warnings.warn(f"gamma-src-infer omitted: inheriting {gamma_train}; pass an explicit value (v2 uses 0.0)", RuntimeWarning, stacklevel=2)
        return float(gamma_train)
    return float(gamma_infer)


def resolve_lambda_zs(weights, override=None):
    """Use the exported ensemble weight, with 1.0 for older exports and explicit zero allowed."""
    value = float(weights.get("lambda_zs", 1.0) if override is None else override)
    if not math.isfinite(value) or value < 0:
        raise ValueError("lambda_zs must be finite and nonnegative")
    return value
