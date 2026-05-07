#!/usr/bin/env python3
"""Generate a bcrypt hash for the dashboard password."""

import getpass
import bcrypt

password = getpass.getpass("Enter dashboard password: ")
confirm = getpass.getpass("Confirm password: ")

if password != confirm:
    print("Passwords do not match.")
    raise SystemExit(1)

hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12))
print(f"\nPaste this into .env:\nDASHBOARD_PASSWORD_HASH={hashed.decode()}")
