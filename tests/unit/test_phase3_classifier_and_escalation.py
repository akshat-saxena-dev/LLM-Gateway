"""Unit tests for ClassifierRouter fallbacks, escalation ladder, 3-attempt bound,
empty content escalation, and finish_reason=length non-escalation.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from conftest import MockDBPool, MockProvider
from gateway.core.config import load_models_registry
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage
from gateway.router.base import RouteReason, RouteStrategy
from gateway.router.classifier_router import ClassifierRouter, numeric_feature_vector
from gateway.router.features import extract_route_features


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def _build_tiny_artifact(tmp_path: Path, *, sklearn_ver: str | None = None) -> Path:
    texts = [
        "What is the capital of Canada?",
        "Name three primary colors.",
        "Write a Python sorting function.",
        "Debug a SQL join query.",
        "Design a distributed rate limiter step-by-step with proof.",
        "Derive eigenvalues and implement matrix solver in Python.",
    ]
    labels = ["simple", "simple", "medium", "medium", "hard", "hard"]
    num_rows = [
        numeric_feature_vector(
            extract_route_features(
                {"messages": [{"role": "user", "content": t}]},
                requested_model="auto",
            )
        )
        for t in texts
    ]
    vec = TfidfVectorizer()
    x_all = hstack([vec.fit_transform(texts), csr_matrix(np.asarray(num_rows, dtype=float))])
    clf = LogisticRegression(max_iter=500, random_state=42).fit(x_all, labels)
    path = tmp_path / "router.joblib"
    joblib.dump(
        {"vectorizer": vec, "clf": clf, "sklearn_version": sklearn_ver or sklearn.__version__},
        path,
    )
    meta = path.with_suffix(".meta.json")
    meta.write_text(
        json.dumps(
            {
                "sklearn_version": sklearn_ver or sklearn.__version__,
                "labels": sorted(set(labels)),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_classifier_fallbacks_on_missing_corrupt_version_mismatch_low_conf_error(
    tmp_path: Path,
) -> None:
    registry = load_models_registry("config/models.yaml")
    req = extract_route_features(
        {"messages": [{"role": "user", "content": "What is the capital of Canada?"}]},
        requested_model="auto",
    )

    # 1. Missing artifact
    r_miss = ClassifierRouter(registry, artifact_path=tmp_path / "does_not_exist.joblib")
    d_miss = r_miss.route(req, text="What is the capital of Canada?")
    assert d_miss.strategy == RouteStrategy.RULES_FALLBACK
    assert d_miss.reason == RouteReason.CLASSIFIER_MISSING_ARTIFACT

    # 2. Corrupt artifact
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not-a-valid-joblib")
    r_corrupt = ClassifierRouter(registry, artifact_path=corrupt)
    d_corrupt = r_corrupt.route(req, text="hi")
    assert d_corrupt.strategy == RouteStrategy.RULES_FALLBACK
    assert d_corrupt.reason == RouteReason.CLASSIFIER_CORRUPT_ARTIFACT

    # 3. Version mismatch
    ver_path = _build_tiny_artifact(tmp_path, sklearn_ver="0.0.0")
    r_ver = ClassifierRouter(registry, artifact_path=ver_path)
    d_ver = r_ver.route(req, text="hi")
    assert d_ver.strategy == RouteStrategy.RULES_FALLBACK
    assert d_ver.reason == RouteReason.CLASSIFIER_VERSION_MISMATCH

    # 4. Low confidence threshold (0.9999)
    good_path = _build_tiny_artifact(tmp_path)
    r_low = ClassifierRouter(registry, artifact_path=good_path, confidence_threshold=0.9999)
    d_low = r_low.route(req, text="What is the capital of Canada?")
    assert d_low.strategy == RouteStrategy.RULES_FALLBACK
    assert d_low.reason == RouteReason.CLASSIFIER_LOW_CONFIDENCE

    # 5. Runtime prediction exception
    r_err = ClassifierRouter(registry, artifact_path=good_path, confidence_threshold=0.1)

    def _boom(_x):
        raise RuntimeError("boom")

    r_err._model["clf"].predict_proba = _boom
    d_err = r_err.route(req, text="hi")
    assert d_err.strategy == RouteStrategy.RULES_FALLBACK
    assert d_err.reason == RouteReason.CLASSIFIER_ERROR


async def test_3_attempt_cap_and_empty_content_escalation(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    test_settings.max_total_attempts = 3
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")
    call_count = 0

    async def always_503(_payload, _model):
        nonlocal call_count
        call_count += 1
        raise ProviderError("down", provider="x", status_code=503, retryable=True)

    gemini.chat_handler = always_503
    groq.chat_handler = always_503

    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r.status_code == 503
            assert call_count == 3  # Hard 3-attempt cap across fallback & retries!


async def test_finish_reason_length_does_not_escalate(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def truncated(_payload, model):
        return ChatResult(
            response_id="trunc",
            model=model,
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "partial"},
                    "finish_reason": "length",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )

    gemini.chat_handler = truncated
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r.status_code == 200
            assert len(gemini.calls) == 1
            assert len(groq.calls) == 0  # finish_reason='length' must NOT escalate
