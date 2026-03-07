"""
Token Extractor - Extract Trae IDE credentials from local storage.

This module reads authentication tokens and device information from Trae's
local storage files on macOS, eliminating the need for manual token extraction.
"""

import json
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


class TraeNotInstalledError(Exception):
    """Raised when Trae IDE is not installed."""

    pass


class TraeNotLoggedInError(Exception):
    """Raised when user is not logged into Trae."""

    pass


class TraeCredentialError(Exception):
    """Raised when credentials cannot be extracted."""

    pass


@dataclass
class TraeCredentials:
    """Container for all Trae IDE credentials and device information."""

    # Token info (from storage.json)
    ide_token: str
    refresh_token: str
    token_expires_at: datetime
    refresh_expires_at: datetime
    user_id: str
    host: str

    # Device info (from files + system)
    machine_id: str  # Hashed machine ID from storage.json (telemetry.machineId)
    device_id: str
    device_brand: str  # Hardware model identifier like "Mac16,10"
    device_type: str  # Always "mac" for macOS
    device_cpu: str
    os_version: str
    ide_version: str
    ide_version_code: str  # Format: YYYYMMDD like "20260120"
    ide_version_type: str = "stable"
    app_id: str = "6eefa01c-1036-4c7e-9ca5-d891f63bfcd8"


def get_macos_storage_paths(app_type: str = "auto") -> dict[str, Path]:
    """
    Get macOS-specific storage file paths for Trae.

    Args:
        app_type: "cn" for Trae CN, "intl" for Trae International, "auto" to auto-detect

    Returns:
        dict mapping storage type to file path
    """
    base_cn = Path.home() / "Library" / "Application Support" / "Trae CN"
    base_intl = Path.home() / "Library" / "Application Support" / "Trae"

    if app_type == "cn":
        base = base_cn
        app_bundle = Path("/Applications/Trae CN.app")
    elif app_type == "intl":
        base = base_intl
        app_bundle = Path("/Applications/Trae.app")
    else:  # auto
        # Prefer CN if both exist
        if base_cn.exists():
            base = base_cn
            app_bundle = Path("/Applications/Trae CN.app")
        else:
            base = base_intl
            app_bundle = Path("/Applications/Trae.app")

    return {
        "storage": base / "User" / "globalStorage" / "storage.json",
        "machineid": base / "machineid",
        "local_env": base / "ModularData" / "ckg_server" / "local_env.json",
        "app_bundle": app_bundle,
        "app_type": app_type if app_type != "auto" else ("cn" if base_cn.exists() else "intl"),
    }


def get_all_trae_apps() -> list[dict[str, Path]]:
    """
    Get storage paths for all installed Trae apps.

    Returns:
        List of dicts for each installed Trae app
    """
    apps = []

    # Check Trae CN
    base_cn = Path.home() / "Library" / "Application Support" / "Trae CN"
    if base_cn.exists():
        apps.append({
            "storage": base_cn / "User" / "globalStorage" / "storage.json",
            "machineid": base_cn / "machineid",
            "local_env": base_cn / "ModularData" / "ckg_server" / "local_env.json",
            "app_bundle": Path("/Applications/Trae CN.app"),
            "app_type": "cn",
        })

    # Check Trae International
    base_intl = Path.home() / "Library" / "Application Support" / "Trae"
    if base_intl.exists():
        apps.append({
            "storage": base_intl / "User" / "globalStorage" / "storage.json",
            "machineid": base_intl / "machineid",
            "local_env": base_intl / "ModularData" / "ckg_server" / "local_env.json",
            "app_bundle": Path("/Applications/Trae.app"),
            "app_type": "intl",
        })

    return apps


def _run_command(cmd: list[str], default: str = "") -> str:
    """Run a shell command and return output, or default on error."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else default
    except Exception:
        return default


def get_system_info() -> dict[str, str]:
    """
    Get macOS system information.

    Returns:
        dict with os_version, device_cpu, device_type, device_brand
    """
    info = {
        "os_version": "",
        "device_cpu": "",
        "device_type": "mac",  # Always "mac" for macOS (per Trae API)
        "device_brand": "Mac",
    }

    # Get OS version: "macOS 26.2"
    version = _run_command(["sw_vers", "-productVersion"])
    if version:
        info["os_version"] = f"macOS {version}"

    # Get hardware info from system_profiler (single call for efficiency)
    profiler_output = _run_command(["system_profiler", "SPHardwareDataType"])

    # Get CPU: Trae sends just "Apple" for Apple Silicon
    cpu = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
    if cpu and "Apple" in cpu:
        cpu = "Apple"
    elif not cpu:
        chip_match = re.search(r"Chip:\s*(.+)", profiler_output)
        if chip_match:
            cpu = "Apple"
    info["device_cpu"] = cpu or "Apple"

    # Get device_brand: Model Identifier like "Mac16,10" (per Trae API)
    model_id_match = re.search(r"Model Identifier:\s*(.+)", profiler_output)
    if model_id_match:
        info["device_brand"] = model_id_match.group(1).strip()

    return info


def _extract_version_code_from_logs() -> Optional[str]:
    """
    Extract the version code from Trae's ai-agent logs.

    The logs contain the exact x-ide-version-code header that Trae sends.
    """
    logs_base = Path.home() / "Library" / "Application Support" / "Trae" / "logs"
    if not logs_base.exists():
        return None

    # Get the most recent log directory
    log_dirs = sorted(logs_base.iterdir(), reverse=True)
    for log_dir in log_dirs[:3]:  # Check recent 3 directories
        ai_agent_logs = (
            list((log_dir / "Modular").glob("ai-agent_*.log"))
            if (log_dir / "Modular").exists()
            else []
        )
        for log_file in ai_agent_logs:
            try:
                content = log_file.read_text(errors="ignore")
                # Look for x-ide-version-code in the log
                match = re.search(r'"x-ide-version-code":\s*"(\d{8})"', content)
                if match:
                    return match.group(1)
            except Exception:
                continue
    return None


def get_ide_version(app_path: Path) -> tuple[str, str]:
    """
    Get IDE version from Trae app bundle.

    Args:
        app_path: Path to Trae.app

    Returns:
        tuple of (version_string, version_code)
        e.g., ("3.5.25", "20260120") - version_code extracted from logs or mapped from version

    Raises:
        TraeNotInstalledError: If Trae is not installed
    """
    if not app_path.exists():
        raise TraeNotInstalledError(f"Trae IDE is not installed at {app_path}")

    plist_path = app_path / "Contents" / "Info.plist"
    version = _run_command(
        ["defaults", "read", str(plist_path), "CFBundleShortVersionString"]
    )

    if not version:
        version = _run_command(["trae", "--version"])
        if version:
            match = re.search(r"[\d.]+", version)
            version = match.group(0) if match else "1.0.0"
        else:
            version = "1.0.0"

    # Try to extract version_code from Trae's logs (most reliable)
    version_code = _extract_version_code_from_logs()

    if not version_code:
        # Check for Trae CN path for logs
        logs_base_cn = Path.home() / "Library" / "Application Support" / "Trae CN" / "logs"
        if logs_base_cn.exists():
            # Similar logic as _extract_version_code_from_logs but for CN
            log_dirs = sorted(logs_base_cn.iterdir(), reverse=True)
            for log_dir in log_dirs[:3]:
                ai_agent_logs = (
                    list((log_dir / "Modular").glob("ai-agent_*.log"))
                    if (log_dir / "Modular").exists()
                    else []
                )
                for log_file in ai_agent_logs:
                    try:
                        content = log_file.read_text(errors="ignore")
                        match = re.search(r'"x-ide-version-code":\s*"(\d{8})"', content)
                        if match:
                            version_code = match.group(1)
                            break
                    except Exception:
                        continue
                if version_code:
                    break

    if not version_code:
        # Fallback: Known version mappings (update as new versions release)
        version_to_code = {
            "3.5.25": "20260120",
            "3.5.24": "20260115",
            "3.5.23": "20260110",
            # Add more as discovered
        }
        version_code = version_to_code.get(version)

    if not version_code:
        # Last resort: use app modification date
        try:
            mtime = app_path.stat().st_mtime
            version_code = datetime.fromtimestamp(mtime).strftime("%Y%m%d")
        except Exception:
            version_code = datetime.now().strftime("%Y%m%d")

    return version, version_code


def _parse_auth_info(storage_data: dict) -> dict:
    """
    Parse the authentication info from storage.json.

    The auth info is stored as a JSON string inside the JSON file.
    """
    auth_key = "iCubeAuthInfo://icube.cloudide"

    if auth_key not in storage_data:
        raise TraeNotLoggedInError(
            "Not logged into Trae. Please open Trae IDE and log in first."
        )

    auth_str = storage_data[auth_key]

    # The value is a JSON string that needs to be parsed again
    try:
        auth_data = json.loads(auth_str)
    except json.JSONDecodeError as e:
        raise TraeCredentialError(f"Failed to parse auth info: {e}")

    required_fields = ["token", "refreshToken", "expiredAt", "userId", "host"]
    for field in required_fields:
        if field not in auth_data:
            raise TraeCredentialError(f"Missing required field: {field}")

    return auth_data


def _parse_datetime(dt_str: str) -> datetime:
    """Parse ISO datetime string to datetime object."""
    # Handle formats like "2026-02-16T21:51:02.659Z"
    dt_str = dt_str.rstrip("Z")
    if "." in dt_str:
        return datetime.fromisoformat(dt_str)
    return datetime.fromisoformat(dt_str)


def extract_credentials(app_type: str = "auto") -> TraeCredentials:
    """
    Extract all credentials from Trae local storage.

    This function reads various local files to gather:
    - IDE token and refresh token from storage.json
    - Machine ID from machineid file
    - Device ID from local_env.json
    - System information (OS, CPU, device type)
    - IDE version from app bundle

    Args:
        app_type: "cn" for Trae CN, "intl" for Trae International, "auto" to auto-detect

    Returns:
        TraeCredentials with all extracted information

    Raises:
        TraeNotInstalledError: If Trae is not installed
        TraeNotLoggedInError: If user is not logged in
        TraeCredentialError: If credentials cannot be extracted
    """
    if platform.system() != "Darwin":
        raise TraeCredentialError(
            f"Unsupported platform: {platform.system()}. Only macOS is supported."
        )

    paths = get_macos_storage_paths(app_type)

    # 1. Check if Trae is installed
    if not paths["app_bundle"].exists():
        raise TraeNotInstalledError(
            "Trae IDE is not installed. Please install from https://www.trae.ai/download"
        )

    # 2. Read storage.json for auth info
    if not paths["storage"].exists():
        raise TraeNotLoggedInError(
            "Trae storage not found. Please open Trae IDE and log in."
        )

    try:
        with open(paths["storage"], "r", encoding="utf-8") as f:
            storage_data = json.load(f)
    except Exception as e:
        raise TraeCredentialError(f"Failed to read storage.json: {e}")

    auth_data = _parse_auth_info(storage_data)

    # 3. Read machine ID - use telemetry.machineId (hashed) from storage.json
    # The raw UUID from machineid file is NOT what Trae API expects
    machine_id = storage_data.get("telemetry.machineId", "")

    if not machine_id:
        raise TraeCredentialError(
            "Could not determine machine ID. telemetry.machineId not found in storage.json"
        )

    # 4. Read device ID from local_env.json
    device_id = ""
    if paths["local_env"].exists():
        try:
            with open(paths["local_env"], "r", encoding="utf-8") as f:
                local_env = json.load(f)
                device_id = local_env.get("device_id", "")
        except Exception:
            pass

    if not device_id:
        raise TraeCredentialError("Could not determine device ID")

    # 5. Get system info
    system_info = get_system_info()

    # 6. Get IDE version
    ide_version, ide_version_code = get_ide_version(paths["app_bundle"])

    # 7. Parse expiration times
    try:
        token_expires_at = _parse_datetime(auth_data["expiredAt"])
        refresh_expires_at = _parse_datetime(
            auth_data.get("refreshExpiredAt", auth_data["expiredAt"])
        )
    except Exception as e:
        raise TraeCredentialError(f"Failed to parse expiration times: {e}")

    return TraeCredentials(
        ide_token=auth_data["token"],
        refresh_token=auth_data["refreshToken"],
        token_expires_at=token_expires_at,
        refresh_expires_at=refresh_expires_at,
        user_id=auth_data["userId"],
        host=auth_data["host"],
        machine_id=machine_id,
        device_id=device_id,
        device_brand=system_info["device_brand"],
        device_type=system_info["device_type"],
        device_cpu=system_info["device_cpu"],
        os_version=system_info["os_version"],
        ide_version=ide_version,
        ide_version_code=ide_version_code,
    )


def validate_credentials(credentials: TraeCredentials) -> tuple[bool, Optional[str]]:
    """
    Validate that credentials are complete and not expired.

    Args:
        credentials: TraeCredentials to validate

    Returns:
        tuple of (is_valid, error_message)
    """
    now = datetime.utcnow()

    if now >= credentials.token_expires_at:
        return False, "IDE token has expired"

    if now >= credentials.refresh_expires_at:
        return False, "Refresh token has expired. Please re-login to Trae IDE."

    required_fields = [
        ("ide_token", credentials.ide_token),
        ("refresh_token", credentials.refresh_token),
        ("machine_id", credentials.machine_id),
        ("device_id", credentials.device_id),
    ]

    for field_name, value in required_fields:
        if not value:
            return False, f"Missing required field: {field_name}"

    return True, None
