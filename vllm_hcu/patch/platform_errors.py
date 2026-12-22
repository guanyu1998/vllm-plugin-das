# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exception shared by PD workers and platform adapters without loading the platform."""

class PatchCompatibilityError(RuntimeError):
    """The imported object is not the audited target vLLM API."""
