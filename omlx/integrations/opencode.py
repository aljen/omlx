"""OpenCode integration."""

from __future__ import annotations

import os
from pathlib import Path

from omlx.integrations.base import Integration, IntegrationContext
from omlx.utils.install import get_cli_command_prefix


class OpenCodeIntegration(Integration):
    """OpenCode integration that writes ~/.config/opencode/opencode.json."""

    CONFIG_PATH = Path.home() / ".config" / "opencode" / "opencode.json"

    def __init__(self):
        super().__init__(
            name="opencode",
            display_name="OpenCode",
            type="config_file",
            install_check="opencode",
            install_hint="curl -fsSL https://opencode.ai/install | bash",
        )

    def get_command(self, ctx: IntegrationContext) -> str:
        return (
            f"{get_cli_command_prefix()} "
            f"launch opencode --model {ctx.model or 'select-a-model'}"
        )

    def configure(self, ctx: IntegrationContext) -> None:
        def updater(config: dict) -> None:
            # OpenCode 2.6+ reads the models, limits and efforts from
            # /v1/models, so the provider lists no models of its own.
            settings = {"baseURL": ctx.openai_base_url}
            if ctx.api_key:
                settings["apiKey"] = ctx.api_key
            config.setdefault("providers", {})["omlx"] = {
                "name": "oMLX",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": settings,
                "discovery": {"format": "openrouter"},
            }

            legacy = config.get("provider")
            if isinstance(legacy, dict):
                legacy.pop("omlx", None)
                if not legacy:
                    del config["provider"]

            # Set as default model
            if ctx.model:
                config["model"] = f"omlx/{ctx.model}"

        self._write_json_config(self.CONFIG_PATH, updater)

    def launch(self, ctx: IntegrationContext) -> None:
        self.configure(ctx)

        env = self._scrubbed_env()
        args = ["opencode", *ctx.extra_args]

        os.execvpe("opencode", args, env)
