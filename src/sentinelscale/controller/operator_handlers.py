"""Kubernetes Operator SDK (`kopf`) integration for SentinelScale (Section III-A).

Allows deploying SentinelScale as an in-cluster Kubernetes Operator watching
Deployments annotated with `sentinelscale.io/enabled: "true"`:

    kopf run -m sentinelscale.controller.operator_handlers --namespace=default
"""

from __future__ import annotations

from typing import Any

from sentinelscale.controller.pipeline import (
    SentinelScaleController,
    build_controller_from_settings,
)
from sentinelscale.models import TargetResource
from sentinelscale.settings import load_settings

try:
    import kopf  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - kopf is optional until deployed in K8s
    kopf = None


_CONTROLLERS: dict[str, SentinelScaleController] = {}


def get_or_create_operator_controller(
    namespace: str, name: str, kind: str = "Deployment"
) -> SentinelScaleController:
    key = f"{namespace}/{kind}/{name}"
    if key not in _CONTROLLERS:
        settings = load_settings()
        _CONTROLLERS[key] = build_controller_from_settings(settings=settings)
    return _CONTROLLERS[key]


if kopf is not None:  # pragma: no cover

    @kopf.on.startup()
    def configure_operator(settings: Any, **_kwargs: Any) -> None:
        settings.posting.enabled = True

    @kopf.timer(
        "apps",
        "v1",
        "deployments",
        annotations={"sentinelscale.io/enabled": "true"},
        interval=15.0,
    )
    def reconcile_deployment_timer(
        name: str, namespace: str, logger: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        controller = get_or_create_operator_controller(namespace=namespace, name=name)
        target = TargetResource(kind="Deployment", name=name, namespace=namespace)
        report = controller.run_single_tick(target=target, log_callback=logger.info)
        return {
            "lastRiskScore": report.risk.smoothed_risk,
            "lastRiskBand": report.risk.band.value,
            "triggered": report.triggered,
        }
