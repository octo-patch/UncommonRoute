"""MiniMax request controls, scoped to verified transports and exact model IDs."""

from urllib.parse import urlparse


FLASH = "minimax-m3.1-flash"
DIRECT_MODELS = {FLASH: "MiniMax-M3.1-Flash", "minimax-m3": "MiniMax-M3", "minimax-m4": "MiniMax-M4"}
EFFORTS = {"low", "medium", "high", "xhigh", "max"}


def is_direct_minimax(url: str) -> bool:
    return urlparse(url).hostname in {"api.minimax.io", "api.minimaxi.com", "api.minimax.cn"}


def apply_minimax_controls(body: dict, url: str, *, anthropic: bool) -> None:
    """Normalize incompatible router controls without changing message history."""
    model = str(body.get("model", "")).lower().split("/", 1)[-1]
    direct = is_direct_minimax(url)
    openrouter_flash = (
        urlparse(url).hostname == "openrouter.ai" and model == f"{FLASH}:free"
    )
    if not direct and not openrouter_flash:
        return
    if (direct and model not in DIRECT_MODELS) or (not direct and not openrouter_flash):
        return
    if direct:
        body["model"] = DIRECT_MODELS[model]
    if model == "minimax-m3":
        # M3 supports thinking on/off but does not tune depth.
        body.pop("reasoning_effort", None)
        if isinstance(body.get("output_config"), dict):
            body["output_config"].pop("effort", None)
        if isinstance(body.get("reasoning"), dict):
            body["reasoning"].pop("effort", None)
        return

    body.pop("service_tier", None)
    if body.get("reasoning_split") is False:
        body.pop("reasoning_split")
    output_config = body.get("output_config") or {}
    reasoning = body.get("reasoning") or {}
    effort = (
        output_config.get("effort") if anthropic else body.get("reasoning_effort")
    ) or reasoning.get("effort") or "max"
    if effort not in EFFORTS:
        effort = "max"
    if openrouter_flash:
        body.pop("thinking", None)
        body.pop("reasoning_effort", None)
        # Keep the full reasoning response available for tool follow-ups.
        body["reasoning"] = {**reasoning, "effort": effort, "exclude": False}
        body["reasoning"].pop("enabled", None)
    elif anthropic:
        body["thinking"] = {"type": "adaptive"}
        body["output_config"] = {**output_config, "effort": effort}
        body.pop("reasoning_effort", None)
        body.pop("reasoning", None)
    else:
        body["thinking"] = {"type": "adaptive"}
        body["reasoning_effort"] = effort
        body.pop("reasoning", None)
