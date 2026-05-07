"""
Load .env file into os.environ.

systemd's EnvironmentFile expands $ in values, which corrupts bcrypt hashes.
This loader reads .env correctly and overrides mangled values for keys that
are known to contain $ characters.
"""

import os

# Keys whose values contain $ and get mangled by systemd
_DOLLAR_KEYS = {"DASHBOARD_PASSWORD_HASH"}

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def load_env(path=ENV_PATH):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            if key in _DOLLAR_KEYS or key not in os.environ:
                os.environ[key] = value
