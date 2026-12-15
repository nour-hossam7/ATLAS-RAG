"""Create the local source database with dedicated owner and read-only roles."""

from __future__ import annotations

import argparse
import os
import subprocess
from typing import Sequence

from atlas_rag.core.config import get_settings

CONTAINER_NAME = "atlas-rag-postgres-1"
DATABASE_NAME = "atlas_ecommerce_source"
ROLE_NAMES = ("atlas_source_owner", "atlas_source_reader")


def _run_psql(
    arguments: Sequence[str], input_text: str | None = None, environment: dict[str, str] | None = None
) -> str:
    docker_command = ["docker", "exec", "-u", "postgres"]
    if input_text is not None:
        docker_command.append("-i")
    for name in ("ATLAS_SOURCE_OWNER_PASSWORD", "ATLAS_SOURCE_READER_PASSWORD"):
        if environment is not None:
            docker_command.extend(["--env", name])
    docker_command.extend(
        [CONTAINER_NAME, "psql", "-X", "-U", "atlas_app", "-d", "postgres", *arguments]
    )
    result = subprocess.run(
        docker_command,
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
        env=environment or os.environ.copy(),
    )
    if result.returncode:
        # Do not expose psql command text or environment values in an exception/log.
        raise RuntimeError(f"Container-local PostgreSQL provisioning failed (exit {result.returncode}).")
    return result.stdout.strip()


def bootstrap_source_database() -> str:
    """Provision once; preserve and leave alone a database that already exists."""

    settings = get_settings()
    owner_password = settings.source_owner_password
    reader_password = settings.source_reader_password
    if owner_password is None or reader_password is None:
        raise RuntimeError("Set ATLAS_SOURCE_OWNER_PASSWORD and ATLAS_SOURCE_READER_PASSWORD before provisioning.")
    if not owner_password.get_secret_value() or not reader_password.get_secret_value():
        raise ValueError("Source database role passwords must not be empty.")
    environment = os.environ.copy()
    environment["ATLAS_SOURCE_OWNER_PASSWORD"] = owner_password.get_secret_value()
    environment["ATLAS_SOURCE_READER_PASSWORD"] = reader_password.get_secret_value()

    state = _run_psql(
        [
            "-A",
            "-t",
            "-F",
            "|",
            "-c",
            "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname='atlas_ecommerce_source'), "
            "EXISTS (SELECT 1 FROM pg_roles WHERE rolname='atlas_source_owner'), "
            "EXISTS (SELECT 1 FROM pg_roles WHERE rolname='atlas_source_reader')",
        ]
    )
    flags = state.split("|") if state else []
    if flags == ["t", "t", "t"]:
        return "existing source database and roles left unchanged"
    if flags != ["f", "f", "f"]:
        raise RuntimeError("Partial source database/role state detected; provisioning stopped to preserve existing data.")

    # The Compose container has no default postgres role (POSTGRES_USER is atlas_app).
    # Use its local admin socket only for this one-time role/database creation. Record
    # seeding itself always connects as atlas_source_owner.
    provisioning_sql = """\
\\getenv owner_password ATLAS_SOURCE_OWNER_PASSWORD
\\getenv reader_password ATLAS_SOURCE_READER_PASSWORD
CREATE ROLE atlas_source_owner LOGIN PASSWORD :'owner_password';
CREATE ROLE atlas_source_reader LOGIN PASSWORD :'reader_password';
CREATE DATABASE atlas_ecommerce_source OWNER atlas_source_owner;
REVOKE CONNECT ON DATABASE atlas_ecommerce_source FROM PUBLIC;
GRANT CONNECT ON DATABASE atlas_ecommerce_source TO atlas_source_owner, atlas_source_reader;
"""
    _run_psql(
        ["-v", "ON_ERROR_STOP=1"],
        provisioning_sql,
        environment,
    )
    return "created separate source database and dedicated roles"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(bootstrap_source_database())


if __name__ == "__main__":
    main()
