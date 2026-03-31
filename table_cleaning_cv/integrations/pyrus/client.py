from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional
from urllib.parse import urljoin

import requests

from ...config import PyrusConfig


class PyrusClient:
    def __init__(
        self,
        pyrus_config: PyrusConfig,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.pyrus_config = pyrus_config
        self.session = session or requests.Session()
        self.access_token: Optional[str] = None
        self.api_url: Optional[str] = None
        self.files_url: Optional[str] = None

    def _normalize_base_url(self, base_url: Optional[str]) -> str:
        if base_url:
            if base_url.endswith("/"):
                return base_url
            return base_url + "/"
        return "https://api.pyrus.com/v4/"

    def _auth_endpoint(self) -> str:
        return "https://accounts.pyrus.com/api/v4/auth"

    def authenticate(self) -> None:
        login_env = self.pyrus_config.bot_login_env
        key_env = self.pyrus_config.bot_key_env
        if not login_env or not key_env:
            raise ValueError("Pyrus bot_login_env and bot_key_env must be configured before sync.")

        login = os.getenv(login_env)
        security_key = os.getenv(key_env)
        if not login or not security_key:
            raise ValueError(
                "Missing Pyrus credentials in environment variables {0} / {1}.".format(login_env, key_env)
            )

        response = self.session.post(
            self._auth_endpoint(),
            json={"login": login, "security_key": security_key},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        self.access_token = payload["access_token"]
        self.api_url = self._normalize_base_url(payload.get("api_url") or self.pyrus_config.base_url)
        files_url = payload.get("files_url") or self.api_url
        self.files_url = self._normalize_base_url(files_url)

    def _headers(self) -> Dict[str, str]:
        if not self.access_token:
            self.authenticate()
        return {"Authorization": "Bearer {0}".format(self.access_token)}

    def _request(
        self,
        method: str,
        url: str,
        *,
        json_payload: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
    ) -> requests.Response:
        retries = max(1, self.pyrus_config.max_retries)
        last_error: Optional[Exception] = None

        for attempt in range(retries):
            try:
                response = self.session.request(
                    method,
                    url,
                    json=json_payload,
                    files=files,
                    headers=self._headers(),
                    timeout=60,
                )
                if response.status_code == 401 and attempt + 1 < retries:
                    self.authenticate()
                    continue
                if response.status_code in {429, 500, 502, 503, 504} and attempt + 1 < retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(0.5 * (attempt + 1))

        if last_error is None:
            raise RuntimeError("Pyrus request failed without a captured exception.")
        raise last_error

    def create_form_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_url:
            self.authenticate()
        response = self._request("POST", urljoin(self.api_url, "tasks"), json_payload=payload)
        return response.json()

    def add_comment(self, task_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_url:
            self.authenticate()
        response = self._request("POST", urljoin(self.api_url, "tasks/{0}/comments".format(task_id)), json_payload=payload)
        return response.json()

    def upload_file(self, path) -> str:
        if not self.files_url:
            self.authenticate()

        upload_path = "v4/files/upload" if "v4/" not in self.files_url else "files/upload"
        with open(path, "rb") as handle:
            response = self._request(
                "POST",
                urljoin(self.files_url, upload_path),
                files={"file": (path.name, handle)},
            )
        payload = response.json()
        if "guid" in payload:
            return str(payload["guid"])
        if "file_guid" in payload:
            return str(payload["file_guid"])
        raise ValueError("Pyrus file upload response did not contain guid or file_guid.")
