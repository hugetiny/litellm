"""
Token Refresher - Handle Trae IDE token refresh via API.

This module provides functionality to:
- Refresh IDE tokens before they expire
- Update the local storage file so Trae IDE also benefits
- Run as a background task for automatic refresh
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import httpx

if TYPE_CHECKING:
    from .token_extractor import TraeCredentials

logger = logging.getLogger(__name__)

# Refresh token 1 hour before expiration
REFRESH_BUFFER = timedelta(hours=1)

# Check token status every 10 minutes
CHECK_INTERVAL_SECONDS = 600


class TokenRefreshError(Exception):
    """Raised when token refresh fails."""

    pass


async def refresh_token(
    credentials: "TraeCredentials",
) -> tuple[str, datetime, str]:
    """
    Refresh the IDE token using the refresh token.

    Args:
        credentials: Current credentials with refresh token

    Returns:
        tuple of (new_token, new_expires_at, new_refresh_token)

    Raises:
        TokenRefreshError: If refresh fails
    """
    url = f"{credentials.host}/cloudide/api/v3/trae/oauth/ExchangeToken"

    payload = {
        "ClientID": "",  # Empty string works per auth.js
        "RefreshToken": credentials.refresh_token,
        "ClientSecret": "-",
        "UserID": "",
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code != 200:
                raise TokenRefreshError(
                    f"Token refresh failed with status {response.status_code}: "
                    f"{response.text}"
                )

            result = response.json()

            if "Result" not in result:
                raise TokenRefreshError(f"Unexpected response format: {result}")

            token_data = result["Result"]
            new_token = token_data.get("Token")
            expires_at_str = token_data.get("ExpiredAt")
            new_refresh_token = token_data.get(
                "RefreshToken", credentials.refresh_token
            )

            if not new_token:
                raise TokenRefreshError("No token in refresh response")

            # Parse expiration time
            if expires_at_str:
                expires_at_str = expires_at_str.rstrip("Z")
                if "." in expires_at_str:
                    new_expires_at = datetime.fromisoformat(expires_at_str)
                else:
                    new_expires_at = datetime.fromisoformat(expires_at_str)
            else:
                # Default to 14 days from now if not provided
                new_expires_at = datetime.utcnow() + timedelta(days=14)

            logger.info(f"Token refreshed successfully, expires at {new_expires_at}")
            return new_token, new_expires_at, new_refresh_token

    except httpx.RequestError as e:
        raise TokenRefreshError(f"Network error during token refresh: {e}")
    except json.JSONDecodeError as e:
        raise TokenRefreshError(f"Invalid JSON response: {e}")


from .token_extractor import get_macos_storage_paths

def _get_storage_path() -> Path:
    """Get the storage.json path."""
    paths = get_macos_storage_paths()
    return paths["storage"]


async def update_storage_file(
    new_token: str,
    expires_at: datetime,
    new_refresh_token: Optional[str] = None,
) -> None:
    """
    Update the token in storage.json so Trae IDE also gets the refreshed token.

    This creates a symbiotic relationship - both this service and Trae IDE
    benefit from refreshed tokens.

    Args:
        new_token: The new IDE token
        expires_at: New expiration time
        new_refresh_token: New refresh token (if provided)
    """
    storage_path = _get_storage_path()

    if not storage_path.exists():
        logger.warning("Storage file not found, skipping update")
        return

    try:
        # Read current storage
        with open(storage_path, "r", encoding="utf-8") as f:
            storage_data = json.load(f)

        auth_key = "iCubeAuthInfo://icube.cloudide"
        if auth_key not in storage_data:
            logger.warning("Auth key not found in storage, skipping update")
            return

        # Parse the nested JSON
        auth_data = json.loads(storage_data[auth_key])

        # Update token and expiration
        auth_data["token"] = new_token
        auth_data["expiredAt"] = expires_at.isoformat() + "Z"

        if new_refresh_token:
            auth_data["refreshToken"] = new_refresh_token

        # Write back the nested JSON as a string
        storage_data[auth_key] = json.dumps(auth_data)

        # Write atomically: write to temp file then rename
        temp_path = storage_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(storage_data, f, indent=4)

        temp_path.replace(storage_path)
        logger.info("Storage file updated with new token")

    except Exception as e:
        logger.error(f"Failed to update storage file: {e}")
        # Don't raise - this is a best-effort operation


def should_refresh_token(credentials: "TraeCredentials") -> bool:
    """
    Check if token should be refreshed.

    Returns True if token expires within REFRESH_BUFFER time.
    """
    now = datetime.utcnow()
    time_until_expiry = credentials.token_expires_at - now

    if time_until_expiry <= timedelta(0):
        logger.warning("Token has already expired!")
        return True

    if time_until_expiry < REFRESH_BUFFER:
        logger.info(f"Token expires in {time_until_expiry}, within refresh buffer")
        return True

    return False


async def token_refresh_background_task(
    get_credentials: Callable[[], "TraeCredentials"],
    update_credentials: Callable[[str, datetime, Optional[str]], None],
    shutdown_event: asyncio.Event,
) -> None:
    """
    Background task that checks token expiration periodically and refreshes
    proactively before expiration.

    Args:
        get_credentials: Callback to get current credentials
        update_credentials: Callback to update credentials after refresh
        shutdown_event: Event to signal shutdown
    """
    logger.info(
        f"Token refresh background task started "
        f"(check interval: {CHECK_INTERVAL_SECONDS}s, "
        f"refresh buffer: {REFRESH_BUFFER})"
    )

    while not shutdown_event.is_set():
        try:
            credentials = get_credentials()

            if should_refresh_token(credentials):
                logger.info("Initiating token refresh...")
                try:
                    new_token, new_expires, new_refresh = await refresh_token(
                        credentials
                    )

                    # Update in-memory credentials
                    update_credentials(new_token, new_expires, new_refresh)

                    # Update storage file for Trae IDE
                    await update_storage_file(new_token, new_expires, new_refresh)

                    logger.info("Token refresh completed successfully")

                except TokenRefreshError as e:
                    logger.error(f"Token refresh failed: {e}")
                    # Will retry on next interval

            else:
                time_until_expiry = credentials.token_expires_at - datetime.utcnow()
                logger.debug(f"Token valid, expires in {time_until_expiry}")

        except Exception as e:
            logger.error(f"Error in token refresh task: {e}")

        # Wait for next check interval or shutdown
        try:
            await asyncio.wait_for(
                shutdown_event.wait(),
                timeout=CHECK_INTERVAL_SECONDS,
            )
            # If we get here, shutdown was requested
            break
        except asyncio.TimeoutError:
            # Normal timeout, continue loop
            pass

    logger.info("Token refresh background task stopped")
