"""pytest bootstrap for the agent service.

Ensures the parent ``AI-Integration`` directory is on sys.path so the
shared contract package (``shared.schemas``) can be imported from tests.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Also make the agent_service package importable as `app...`.
_SERVICE_ROOT = os.path.join(_REPO_ROOT, "agent_service")
if _SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _SERVICE_ROOT)