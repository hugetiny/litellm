"""
Credentials Manager - Singleton manager for Trae IDE credentials.

This module provides a centralized, thread-safe way to manage credentials
with automatic token extraction and background refresh.
"""

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from typing import ClassVar, Optional

from .token_extractor import (
    TraeCredentials,
    TraeCredentialError,
    TraeNotInstalledError,
    TraeNotLoggedInError,
    extract_credentials,
    validate_credentials,
)
from .token_refresher import token_refresh_background_task

from .chat import get_trae_api_base

logger = logging.getLogger(__name__)


class CredentialsManager:
    """
    Credential manager with thread-safe token access.

    This class integrates token extraction from local Trae storage
    and background refresh to keep tokens valid.

    Usage:
        manager = CredentialsManager.get_instance("cn")  # or "intl"
        manager.initialize()
        headers = manager.get_headers()
    """

    _instances: ClassVar[dict[str, "CredentialsManager"]] = {}
    _instance_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, app_type: str = "auto") -> None:
        """Initialize the manager (use get_instance() instead)."""
        self._app_type = app_type
        self._credentials: Optional[TraeCredentials] = None
        self._credentials_lock = threading.Lock()
        self._refresh_task: Optional[asyncio.Task] = None
        self._shutdown_event: Optional[asyncio.Event] = None
        self._initialized = False

    @classmethod
    def get_instance(cls, app_type: str = "auto") -> "CredentialsManager":
        """
        Get or create a CredentialsManager instance for the specified app type.

        Args:
            app_type: "cn" for Trae CN, "intl" for Trae International, "auto" to auto-detect

        Returns:
            The CredentialsManager instance for the specified app type
        """
        key = app_type
        if key not in cls._instances:
            with cls._instance_lock:
                if key not in cls._instances:
                    cls._instances[key] = cls(app_type)
        return cls._instances[key]

    @classmethod
    def reset_instance(cls, app_type: Optional[str] = None) -> None:
        """
        Reset the CredentialsManager instance(s).

        Args:
            app_type: Specific app type to reset, or None to reset all
        """
        with cls._instance_lock:
            if app_type is None:
                for manager in cls._instances.values():
                    manager._initialized = False
                    manager._credentials = None
                cls._instances.clear()
            elif app_type in cls._instances:
                cls._instances[app_type]._initialized = False
                cls._instances[app_type]._credentials = None
                del cls._instances[app_type]

    def initialize(
        self,
        env_overrides: Optional[dict[str, str]] = None,
    ) -> None:
        """
        Initialize credentials from Trae storage with optional .env overrides.

        Args:
            env_overrides: Dict of individual values to override from .env
                          Keys should match TraeCredentials field names.

        Raises:
            TraeNotInstalledError: If Trae is not installed
            TraeNotLoggedInError: If user is not logged in
            TraeCredentialError: If credentials cannot be extracted
        """
        if self._initialized:
            # logger.warning("CredentialsManager already initialized")
            return

        # Extract credentials from local storage for the specified app type
        self._credentials = extract_credentials(self._app_type)

        # Apply individual .env overrides
        if env_overrides:
            override_fields = {}
            for key, value in env_overrides.items():
                if value and hasattr(self._credentials, key):
                    override_fields[key] = value
                    logger.info(f"Applied .env override for: {key}")

            if override_fields:
                self._credentials = replace(self._credentials, **override_fields)

        # Validate credentials
        is_valid, error_msg = validate_credentials(self._credentials)
        if not is_valid:
            raise TraeCredentialError(f"Invalid credentials: {error_msg}")

        self._initialized = True
        logger.info("CredentialsManager initialized successfully")

    def is_initialized(self) -> bool:
        """Check if manager is initialized."""
        return self._initialized

    def get_credentials(self) -> TraeCredentials:
        """
        Get current credentials (thread-safe).

        Returns:
            Current TraeCredentials

        Raises:
            RuntimeError: If not initialized
        """
        if not self._initialized or self._credentials is None:
            raise RuntimeError(
                "CredentialsManager not initialized. Call initialize() first."
            )

        with self._credentials_lock:
            return self._credentials

    def get_current_token(self) -> str:
        """
        Get current valid IDE token.

        Returns:
            The IDE token string
        """
        return self.get_credentials().ide_token

    async def ensure_valid_credentials(self) -> TraeCredentials:
        """
        Ensure credentials are initialized and valid.

        Returns:
            The validated TraeCredentials
        """
        if not self._initialized:
            self.initialize()
            
            # Start background refresh automatically on first initialization
            if self._refresh_task is None:
                try:
                    await self.start_background_refresh()
                except Exception as e:
                    logger.warning(f"Failed to start background refresh: {e}")
                    
        return self.get_credentials()

    def get_headers(self, endpoint_path: str = "/api/ide/v1/chat") -> dict[str, str]:
        """
        Get complete headers dict for Trae API requests.

        Args:
            endpoint_path: API endpoint path

        Returns:
            Dict of HTTP headers for Trae API
        """
        creds = self.get_credentials()
        api_base = get_trae_api_base(creds.host)
        
        # Determine package-type based on host
        package_type = "stable_i18n"
        if "trae-api-cn" in api_base or "trae.com.cn" in api_base or "trae.cn" in api_base:
            package_type = "stable_cn"

        return {
            "content-type": "application/json",
            "user-agent": "TraeClient/TTNet",
            "accept": "*/*",
            "accept-encoding": "gzip, deflate", # Removed br, zstd to avoid decoding issues
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "no-cors",
            "sec-fetch-site": "none",
            "x-ahanet-timeout": "86400",
            "x-app-id": creds.app_id,
            "x-app-version": "default",
            "x-app-version-code": creds.ide_version_code,
            "x-bridge-transport": "aha",
            "x-device-brand": creds.device_brand,
            "x-device-cpu": creds.device_cpu,
            "x-device-id": creds.device_id,
            "x-device-type": creds.device_type,
            "x-ide-token": creds.ide_token,
            "x-ide-version": creds.ide_version,
            "x-ide-version-code": creds.ide_version_code,
            "x-ide-version-type": creds.ide_version_type,
            "x-lgw-req-sdk-type": "3",
            "x-machine-id": creds.machine_id,
            "x-os-version": creds.os_version,
            "x-ss-dp": "677332",
            "store-country-code": "ru",
            "store-country-code-src": "uid",
            "app-version": creds.ide_version,
            "package-type": package_type,
            "request-traffic-type": "prod",
            "referer": f"{api_base}{endpoint_path}",
        }

    def get_per_request_headers(self, endpoint_path: str) -> dict[str, str]:
        """
        Get per-request headers that change on each call.

        Args:
            endpoint_path: API endpoint path like '/api/ide/v1/chat'

        Returns:
            Dict of per-request headers with unique values
        """
        return {
            "x-request-id": f"req_{uuid.uuid4()}",
            "x-trae-request-id": str(uuid.uuid4()),
            "x-requested-at": str(int(time.time())),
            "x-custom-trace-id": uuid.uuid4().hex,
            "x-tt-trace-id": f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01",
        }

    def _update_credentials(
        self,
        new_token: str,
        new_expires_at: datetime,
        new_refresh_token: Optional[str] = None,
    ) -> None:
        """
        Update credentials after token refresh (internal use).

        Args:
            new_token: New IDE token
            new_expires_at: New expiration time
            new_refresh_token: New refresh token (if provided)
        """
        with self._credentials_lock:
            if self._credentials is None:
                return

            update_fields = {
                "ide_token": new_token,
                "token_expires_at": new_expires_at,
            }

            if new_refresh_token:
                update_fields["refresh_token"] = new_refresh_token

            self._credentials = replace(self._credentials, **update_fields)

        logger.info(f"Credentials updated, new expiry: {new_expires_at}")

    async def start_background_refresh(self) -> None:
        """
        Start the background token refresh task.

        This task runs periodically to check token expiration and
        refresh proactively before expiration.
        """
        if self._refresh_task is not None:
            logger.warning("Background refresh already running")
            return

        if not self._initialized:
            raise RuntimeError("Cannot start refresh task: not initialized")

        self._shutdown_event = asyncio.Event()
        self._refresh_task = asyncio.create_task(
            token_refresh_background_task(
                get_credentials=self.get_credentials,
                update_credentials=self._update_credentials,
                shutdown_event=self._shutdown_event,
            )
        )
        logger.info("Background token refresh task started")

    async def shutdown(self) -> None:
        """
        Clean shutdown of background tasks.

        Should be called during application shutdown.
        """
        if self._shutdown_event is not None:
            self._shutdown_event.set()

        if self._refresh_task is not None:
            try:
                await asyncio.wait_for(self._refresh_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._refresh_task.cancel()
                try:
                    await self._refresh_task
                except asyncio.CancelledError:
                    pass
            self._refresh_task = None

        logger.info("CredentialsManager shutdown complete")

    def get_status(self) -> dict:
        """
        Get current status for health checks.

        Returns:
            Dict with status information
        """
        if not self._initialized or self._credentials is None:
            return {
                "initialized": False,
                "error": "Not initialized",
            }

        creds = self._credentials
        now = datetime.utcnow()
        time_until_expiry = creds.token_expires_at - now

        return {
            "initialized": True,
            "user_id": creds.user_id,
            "token_expires_at": creds.token_expires_at.isoformat() + "Z",
            "token_valid": time_until_expiry.total_seconds() > 0,
            "seconds_until_expiry": max(0, int(time_until_expiry.total_seconds())),
            "ide_version": creds.ide_version,
            "device_type": creds.device_type,
            "refresh_task_running": self._refresh_task is not None
            and not self._refresh_task.done(),
        }

    async def ensure_valid_credentials(self) -> TraeCredentials:
        """
        Ensure credentials are initialized and valid.
        This is a helper method to be called before requests.
        """
        if not self._initialized:
            self.initialize()
        
        return self.get_credentials()
