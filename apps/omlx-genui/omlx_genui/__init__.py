# SPDX-License-Identifier: Apache-2.0
"""oMLX GenUI: the agent-first dashboard, mounted by omlx.server at /ui."""

from .routes import GenUIHost, router, set_host

__all__ = ["GenUIHost", "router", "set_host"]
