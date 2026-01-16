"""
Pytest configuration and fixtures for barbless tests.

This module sets up the test environment, including JAVA_HOME and FLINK_HOME
detection for PyFlink tests.
"""

import os
import subprocess
import sys
from pathlib import Path


def _find_java_home() -> str | None:
    """
    Attempt to find JAVA_HOME for PyFlink tests.

    PyFlink requires JAVA_HOME to be set to run. This function tries multiple
    strategies to locate a valid Java installation.

    Returns:
        Path to Java home directory, or None if not found.
    """
    # Strategy 1: Check if JAVA_HOME is already set
    if java_home := os.environ.get("JAVA_HOME"):
        return java_home

    # Strategy 2: Use `java -XshowSettings:properties` to find java.home
    try:
        result = subprocess.run(
            ["java", "-XshowSettings:properties", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        # Parse output for java.home property
        for line in result.stderr.splitlines():
            if "java.home" in line:
                # Format: "    java.home = /path/to/java"
                java_home = line.split("=", 1)[1].strip()
                if Path(java_home).exists():
                    return java_home
    except (subprocess.TimeoutExpired, FileNotFoundError, IndexError):
        pass

    # Strategy 3: Common Java installation paths (Linux/WSL)
    common_paths = [
        "/usr/lib/jvm/default-java",
        "/usr/lib/jvm/java-21-openjdk-amd64",
        "/usr/lib/jvm/java-17-openjdk-amd64",
        "/usr/lib/jvm/java-11-openjdk-amd64",
    ]
    for path in common_paths:
        if Path(path).exists():
            return path

    # Strategy 4: macOS Java home
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["/usr/libexec/java_home"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                java_home = result.stdout.strip()
                if Path(java_home).exists():
                    return java_home
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    return None


def pytest_configure(config):
    """
    Set up JAVA_HOME and FLINK_HOME for PyFlink tests if not already set.

    PyFlink requires both JAVA_HOME and FLINK_HOME to be set. This hook runs once
    at the start of the test session to ensure both are available.
    """
    # Set JAVA_HOME
    if "JAVA_HOME" not in os.environ:
        if java_home := _find_java_home():
            os.environ["JAVA_HOME"] = java_home
            print(f"\n[barbless] Auto-detected JAVA_HOME: {java_home}", file=sys.stderr)
        else:
            print(
                "\n[barbless] Warning: Could not find JAVA_HOME. PyFlink tests may fail.",
                file=sys.stderr,
            )

    # Set FLINK_HOME - point to the pyflink package directory
    if "FLINK_HOME" not in os.environ:
        # Determine pyflink path from site-packages without importing it
        # This avoids namespace conflicts with test modules
        import site
        import sysconfig

        # Try multiple strategies to find pyflink
        possible_paths = []

        # Strategy 1: site-packages from sysconfig
        site_packages = sysconfig.get_path("purelib")
        if site_packages:
            possible_paths.append(Path(site_packages) / "pyflink")

        # Strategy 2: site.getsitepackages()
        for site_dir in site.getsitepackages():
            possible_paths.append(Path(site_dir) / "pyflink")

        # Strategy 3: sys.prefix/lib/python*/site-packages
        python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        possible_paths.append(
            Path(sys.prefix) / "lib" / python_version / "site-packages" / "pyflink"
        )

        # Find first existing path
        flink_home = None
        for pyflink_path in possible_paths:
            if pyflink_path.exists() and pyflink_path.is_dir():
                flink_home = str(pyflink_path)
                break

        if flink_home:
            os.environ["FLINK_HOME"] = flink_home
            print(f"\n[barbless] Auto-detected FLINK_HOME: {flink_home}", file=sys.stderr)
        else:
            print(
                "\n[barbless] Warning: Could not find pyflink directory. PyFlink tests will be skipped.",
                file=sys.stderr,
            )
