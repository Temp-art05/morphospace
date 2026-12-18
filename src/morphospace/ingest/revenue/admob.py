"""AdMob Reporting API v1: doanh thu quảng cáo app × quốc gia × ngày (D-7, nguồn chính khi chưa có MMP).

Env: `ADMOB_CLIENT_ID`, `ADMOB_CLIENT_SECRET`, `ADMOB_REFRESH_TOKEN` (OAuth, scope `admob.readonly`),
`ADMOB_PUBLISHER_ID` (`pub-…`). Token gửi qua header, không nằm trong URL.
- `GET accounts/{pub}/apps`: map `appId` (ca-app-pub-…~…) → `linkedAppInfo.appStoreId` (store id = app_id của
  campaign) ⇒ `app_alias`. App chưa link store ⇒ giữ id AdMob.
- `POST accounts/{pub}/networkReport:generate` (POST ĐỌC, nằm trong allowlist D-8): DATE × APP × COUNTRY,
  ESTIMATED_EARNINGS (micros, xin `currencyCode=USD`), IMPRESSIONS, AD_REQUESTS, MATCHED_REQUESTS. Trả mảng
  header/row/footer.
Ngày theo múi giờ báo cáo của tài khoản AdMob (thường America/Los_Angeles) ⇒ lệch ranh giới ngày với mạng
quảng cáo.
API miễn phí ⇒ không đi qua `budget`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from morphospace.ingest.base import num, require_env
from morphospace.ingest.http import ApiClient, paginate_token
from morphospace.ingest.normalize import geo_code
from morphospace.ingest.revenue.base import RevenueRow

BASE = "https://admob.googleapis.com/v1"
TOKEN_URL = "https://oauth2.googleapis.com/token"
METRICS = ["ESTIMATED_EARNINGS", "IMPRESSIONS", "AD_REQUESTS", "MATCHED_REQUESTS"]


def _d(d: date) -> dict:
    return {"year": d.year, "month": d.month, "day": d.day}


class AdMobSource:
    name = "admob"

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ):
        env = require_env(
            "ADMOB_CLIENT_ID", "ADMOB_CLIENT_SECRET", "ADMOB_REFRESH_TOKEN", "ADMOB_PUBLISHER_ID"
        )
        self.env = env
        pub = env["ADMOB_PUBLISHER_ID"]
        self.account = pub if pub.startswith("accounts/") else f"accounts/{pub}"
        self.api = ApiClient(
            BASE, transport=transport, sleep=sleep, max_retries=max_retries,
            secrets=[env["ADMOB_CLIENT_SECRET"], env["ADMOB_REFRESH_TOKEN"]],
        )  # fmt: skip
        self._access: str | None = None
        self._expires = 0.0
        self._apps: dict[str, str] | None = None

    def _token(self) -> str:
        if self._access and time.monotonic() < self._expires - 60:
            return self._access
        body = self.api.post_json(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": self.env["ADMOB_CLIENT_ID"],
                "client_secret": self.env["ADMOB_CLIENT_SECRET"],
                "refresh_token": self.env["ADMOB_REFRESH_TOKEN"],
            },
        )
        self._access = body["access_token"]
        self.api.add_secret(self._access)
        self._expires = time.monotonic() + float(body.get("expires_in", 3600))
        return self._access

    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token()}"}

    def apps(self) -> dict[str, str]:
        """AdMob appId → store id (chỉ app đã link store)."""
        if self._apps is None:
            self._apps = {}
            for a in paginate_token(
                self.api, f"/{self.account}/apps", items=lambda b: b.get("apps") or [], headers=self._auth()
            ):
                store = (a.get("linkedAppInfo") or {}).get("appStoreId")
                if a.get("appId") and store:
                    self._apps[a["appId"]] = store
        return self._apps

    def aliases(self) -> list[tuple[str, str, str]]:
        return [("admob", ext, app) for ext, app in sorted(self.apps().items())]

    def _report(self, date_from: date, date_to: date) -> list:
        spec = {
            "dateRange": {"startDate": _d(date_from), "endDate": _d(date_to)},
            "dimensions": ["DATE", "APP", "COUNTRY"],
            "metrics": METRICS,
            "localizationSettings": {"currencyCode": "USD"},
        }
        body = self.api.post_json(
            f"/{self.account}/networkReport:generate", json={"reportSpec": spec}, headers=self._auth()
        )
        return body if isinstance(body, list) else [body]

    def pull(self, date_from: date, date_to: date) -> Iterator[RevenueRow]:
        apps = self.apps()
        for part in self._report(date_from, date_to):
            row = part.get("row")
            if not row:
                continue
            dims, m = row.get("dimensionValues") or {}, row.get("metricValues") or {}
            day = str((dims.get("DATE") or {}).get("value") or "")
            geo = geo_code((dims.get("COUNTRY") or {}).get("value"))
            admob_app = (dims.get("APP") or {}).get("value")
            if len(day) != 8 or not geo or not admob_app:
                continue
            micros = num((m.get("ESTIMATED_EARNINGS") or {}).get("microsValue"))
            yield RevenueRow(
                date=date(int(day[:4]), int(day[4:6]), int(day[6:])),
                app_id=apps.get(admob_app, admob_app),
                geo=geo,
                source="admob",
                revenue_usd=(micros or 0.0) / 1e6,
                impressions=num((m.get("IMPRESSIONS") or {}).get("integerValue"), int),
                ad_requests=num((m.get("AD_REQUESTS") or {}).get("integerValue"), int),
                matched=num((m.get("MATCHED_REQUESTS") or {}).get("integerValue"), int),
                extra={"admob_app_id": admob_app},
            )
