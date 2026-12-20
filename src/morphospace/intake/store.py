"""Đọc app từ nguồn hợp lệ (P14) → bảng `app` + ảnh store (`app_media`, MediaStore).

Nguồn (không cào HTML trái ToS):
- App Store: iTunes Lookup API công khai (`itunes.apple.com/lookup`, miễn phí, không key).
- App CỦA MÌNH: Google Play Developer API (service account, R-16: tạo edit nháp để ĐỌC listing, không bao giờ
  commit/xoá) và App Store Connect API (JWT ES256, R-17, chỉ GET).
- File xuất danh sách app của Diandian (R-12) — đọc bảng, không tải URL trong file.
- Nhập tay: tên + mô tả (+ ảnh) cho app chưa lên store, hoặc app Android không phải của mình.

Google Play không có API công khai đọc listing app người khác ⇒ chỉ tạo `app` khung + gợi ý nhập tay/Diandian.
Mọi HTTP qua `ingest.http.ApiClient` (guard D-8) với transport inject; ảnh tải bằng `Downloader.download` (đã
`ensure_free`), chỉ từ URL do API trả về; ảnh store KHÔNG vào bảng `creative` (để không lẫn vào bản đồ
creative).
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import httpx

from morphospace.disk import ensure_free
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import AssetRef
from morphospace.ingest.http import ApiClient, ApiError
from morphospace.store.media import IMAGE_EXT, MediaStore

ITUNES = "https://itunes.apple.com"
PLAY_API = "https://androidpublisher.googleapis.com/androidpublisher/v3"
ASC_API = "https://api.appstoreconnect.apple.com/v1"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
PLAY_SCOPE = "https://www.googleapis.com/auth/androidpublisher"
# biến .env (giá trị KHÔNG bao giờ log/in)
ENV_PLAY_SA = "GOOGLE_PLAY_SERVICE_ACCOUNT_FILE"
ENV_ASC = ("APP_STORE_CONNECT_KEY_ID", "APP_STORE_CONNECT_ISSUER_ID", "APP_STORE_CONNECT_KEY_FILE")
PLAY_HINT = (
    "Google Play không có API công khai đọc listing app người khác: dán mô tả/ảnh bằng "
    "`--description/--screenshots`, hoặc đưa file Diandian bằng `--diandian FILE`. App của mình: điền "
    f"{ENV_PLAY_SA} (R-16) rồi thêm `--owned`."
)
MAX_DESC = 8000

_APPLE = re.compile(r"apps\.apple\.com/(?:([a-z]{2})/)?(?:app/)?(?:[^/?#]+/)?id(\d{5,12})", re.I)
_PLAY = re.compile(
    r"(?:play\.google\.com/store/apps/details|market://details)\?(?:[^#]*&)?id=([A-Za-z0-9_.]+)", re.I
)
_PKG = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")
_ID = re.compile(r"^(?:id)?(\d{5,12})$", re.I)


class AppRef(NamedTuple):
    platform: str  # ios | android
    store_id: str | None  # iOS: chuỗi số store; Android: package
    bundle_id: str | None
    country: str | None


class AppNotFound(LookupError):
    pass


def parse_ref(link_or_id: str, platform: str | None = None) -> AppRef:
    """Link store / id → `AppRef`. Sai dạng ⇒ ValueError (không đoán)."""
    s = (link_or_id or "").strip()
    if platform not in (None, "ios", "android"):
        raise ValueError(f"platform phải là ios | android, nhận {platform!r}")
    if m := _APPLE.search(s):
        return AppRef("ios", m.group(2), None, (m.group(1) or "").lower() or None)
    if m := _PLAY.search(s):
        return AppRef("android", m.group(1), m.group(1), None)
    if m := _ID.match(s):
        if platform == "android":
            raise ValueError(f"{s!r} là id App Store (số), không phải package Android")
        return AppRef("ios", m.group(1), None, None)
    if _PKG.match(s):
        if platform == "ios":
            return AppRef("ios", None, s, None)
        return AppRef("android", s, s, None)
    raise ValueError(
        f"không nhận dạng được app {s!r}: dùng link App Store (…/id123), link Google Play (…?id=com.x.y), "
        "id số (id123 / 123) hoặc package (com.x.y)"
    )


@dataclass
class AppListing:
    ref: AppRef | None
    name: str
    source: str
    store_id: str | None = None
    bundle_id: str | None = None
    platform: str | None = None
    developer: str | None = None
    description: str | None = None
    store_genres: list[str] = field(default_factory=list)
    rating: float | None = None
    rating_count: int | None = None
    languages: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    store_url: str | None = None
    icon_url: str | None = None
    screenshot_urls: list[str] = field(default_factory=list)
    icon_file: Path | None = None
    screenshot_files: list[Path] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    headers: dict[str, str] | None = None  # header tải ảnh (Play Developer cần token)


class StoreReader(Protocol):
    source: str

    def available(self) -> bool: ...

    def read(self, ref: AppRef) -> AppListing | None: ...


def _client(base: str, transport, token: str | None = None) -> ApiClient:
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return ApiClient(
        base, transport=transport, headers=headers, secrets=[token or ""], max_retries=3, timeout=30.0
    )


def _langs(codes) -> list[str]:
    out: list[str] = []
    for c in codes or []:
        v = str(c).split("-")[0].split("_")[0].lower()
        if v and v not in out:
            out.append(v)
    return out


# ---- App Store công khai -----------------------------------------------------------------------------------


class ITunesLookup:
    """iTunes Search API `lookup` (công khai, miễn phí). Thử lần lượt country của link rồi `[intake]
    countries`.
    """

    source = "itunes"

    def __init__(self, cfg, *, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self.transport = transport

    def available(self) -> bool:
        return True

    def read(self, ref: AppRef) -> AppListing | None:
        if ref.platform != "ios":
            return None
        key = {"id": ref.store_id} if ref.store_id else {"bundleId": ref.bundle_id}
        countries = list(dict.fromkeys([c for c in (ref.country, *self.cfg.intake.countries) if c]))
        api = _client(ITUNES, self.transport)
        try:
            for c in countries:
                body = api.get_json("/lookup", params={**key, "country": c, "entity": "software"})
                hits = [r for r in body.get("results", []) if r.get("trackId")]
                if hits:
                    return self._listing(ref, hits[0], c)
        finally:
            api.close()
        return None

    @staticmethod
    def _listing(ref: AppRef, r: dict, country: str) -> AppListing:
        shots = list(r.get("screenshotUrls") or []) or list(r.get("ipadScreenshotUrls") or [])
        return AppListing(
            ref=ref,
            name=r.get("trackName") or "",
            source="itunes",
            store_id=str(r["trackId"]),
            bundle_id=r.get("bundleId"),
            platform="ios",
            developer=r.get("artistName") or r.get("sellerName"),
            description=r.get("description"),
            store_genres=list(r.get("genres") or []),
            rating=r.get("averageUserRating"),
            rating_count=r.get("userRatingCount"),
            languages=_langs(r.get("languageCodesISO2A")),
            countries=[country],
            store_url=(r.get("trackViewUrl") or "").split("?")[0] or None,
            icon_url=r.get("artworkUrl512") or r.get("artworkUrl100"),
            screenshot_urls=shots,
            raw={
                k: r.get(k)
                for k in (
                    "trackId",
                    "bundleId",
                    "primaryGenreName",
                    "genreIds",
                    "price",
                    "contentAdvisoryRating",
                    "kind",
                )
            },
        )


# ---- app của mình ------------------------------------------------------------------------------------------


def _jwt():
    try:
        import jwt  # pyjwt[crypto], extra `store`
    except ImportError as e:
        raise RuntimeError("thiếu pyjwt: `uv sync --extra store`") from e
    return jwt


def play_token(sa_file: Path, *, transport=None) -> str:
    """Service account JSON → access token (OAuth JWT bearer, POST token chỉ đọc đã có trong allowlist)."""
    sa = json.loads(Path(sa_file).read_text())
    now = int(time.time())
    claim = {
        "iss": sa["client_email"],
        "scope": PLAY_SCOPE,
        "aud": GOOGLE_TOKEN,
        "iat": now,
        "exp": now + 3600,
    }
    assertion = _jwt().encode(claim, sa["private_key"], algorithm="RS256")
    api = ApiClient(GOOGLE_TOKEN, transport=transport, secrets=[assertion], max_retries=2)
    try:
        body = api.post_json(
            GOOGLE_TOKEN,
            data={"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": assertion},
        )
    finally:
        api.close()
    return body["access_token"]


def asc_token(key_id: str, issuer: str, key_file: Path) -> str:
    """JWT ES256 cho App Store Connect API (hạn 20 phút)."""
    now = int(time.time())
    return _jwt().encode(
        {"iss": issuer, "iat": now, "exp": now + 1200, "aud": "appstoreconnect-v1"},
        Path(key_file).read_text(),
        algorithm="ES256",
        headers={"kid": key_id},
    )


class PlayDeveloper:
    """Google Play Developer API cho app CỦA MÌNH (R-16). Đọc listing phải tạo edit (`edits.insert`, POST);
    edit nháp KHÔNG bao giờ commit, tự hết hạn. Không gọi commit/DELETE (guard D-8 chặn mọi method khác)."""

    source = "play_dev"

    def __init__(self, cfg, *, transport=None, token_provider: Callable[[], str] | None = None):
        self.cfg = cfg
        self.transport = transport
        self.token_provider = token_provider

    def available(self) -> bool:
        if self.token_provider:
            return True
        f = os.environ.get(ENV_PLAY_SA)
        return bool(f) and Path(f).is_file()

    def _token(self) -> str:
        if self.token_provider:
            return self.token_provider()
        return play_token(Path(os.environ[ENV_PLAY_SA]), transport=self.transport)

    def _create_edit(self, api: ApiClient, pkg: str) -> str:
        # POST tạo edit nháp (chỉ để đọc listing; KHÔNG commit) — mẫu duy nhất trong READ_ONLY_POST
        return api.post_json(f"{PLAY_API}/applications/{pkg}/edits")["id"]

    def read(self, ref: AppRef) -> AppListing | None:
        if ref.platform != "android" or not ref.store_id:
            return None
        token = self._token()
        api = _client(PLAY_API, self.transport, token)
        pkg = ref.store_id
        try:
            edit = self._create_edit(api, pkg)
            base = f"{PLAY_API}/applications/{pkg}/edits/{edit}"
            details = api.get_json(f"{base}/details")
            listings = api.get_json(f"{base}/listings").get("listings", [])
            lang = details.get("defaultLanguage") or (listings[0]["language"] if listings else "en-US")
            main = next((x for x in listings if x.get("language") == lang), listings[0] if listings else {})
            imgs: dict[str, list[str]] = {}
            for kind in ("icon", "phoneScreenshots"):
                try:
                    body = api.get_json(f"{base}/listings/{lang}/{kind}")
                    imgs[kind] = [i["url"] for i in body.get("images", []) if i.get("url")]
                except ApiError:
                    imgs[kind] = []
        finally:
            api.close()
        if not main:
            return None
        desc = "\n\n".join(x for x in (main.get("shortDescription"), main.get("fullDescription")) if x)
        return AppListing(
            ref=ref,
            name=main.get("title") or pkg,
            source=self.source,
            store_id=pkg,
            bundle_id=pkg,
            platform="android",
            description=desc or None,
            languages=_langs(x.get("language") for x in listings),
            icon_url=(imgs.get("icon") or [None])[0],
            screenshot_urls=imgs.get("phoneScreenshots", []),
            raw={"default_language": lang},
            # ảnh Play (googleusercontent) là URL công khai: KHÔNG gửi token androidpublisher sang host ảnh
        )


class AppStoreConnect:
    """App Store Connect API cho app CỦA MÌNH (R-17): chỉ GET; JWT ES256 (extra `store`)."""

    source = "asc"

    def __init__(self, cfg, *, transport=None, token_provider: Callable[[], str] | None = None):
        self.cfg = cfg
        self.transport = transport
        self.token_provider = token_provider

    def available(self) -> bool:
        if self.token_provider:
            return True
        vals = [os.environ.get(k) for k in ENV_ASC]
        return all(vals) and Path(vals[2]).is_file()

    def _token(self) -> str:
        if self.token_provider:
            return self.token_provider()
        kid, iss, f = (os.environ[k] for k in ENV_ASC)
        return asc_token(kid, iss, Path(f))

    def read(self, ref: AppRef) -> AppListing | None:
        if ref.platform != "ios":
            return None
        token = self._token()
        api = _client(ASC_API, self.transport, token)
        try:
            if ref.bundle_id:
                apps = api.get_json(f"{ASC_API}/apps", params={"filter[bundleId]": ref.bundle_id}).get(
                    "data", []
                )
            else:
                apps = [api.get_json(f"{ASC_API}/apps/{ref.store_id}").get("data")]
            apps = [a for a in apps if a]
            if not apps:
                return None
            a = apps[0]
            aid, attr = a["id"], a.get("attributes", {})
            genres: list[str] = []
            for info in api.get_json(f"{ASC_API}/apps/{aid}/appInfos").get("data", [])[:1]:
                rel = info.get("relationships", {})
                for k in ("primaryCategory", "primarySubcategoryOne"):
                    cid = ((rel.get(k) or {}).get("data") or {}).get("id")
                    if cid and cid not in genres:
                        genres.append(cid)
            vers = api.get_json(f"{ASC_API}/apps/{aid}/appStoreVersions", params={"limit": 1}).get("data", [])
            locs = []
            if vers:
                url = f"{ASC_API}/appStoreVersions/{vers[0]['id']}/appStoreVersionLocalizations"
                locs = [x.get("attributes", {}) for x in api.get_json(url).get("data", [])]
        finally:
            api.close()
        primary = attr.get("primaryLocale") or "en-US"
        main = next((x for x in locs if x.get("locale") == primary), locs[0] if locs else {})
        return AppListing(
            ref=ref,
            name=attr.get("name") or aid,
            source=self.source,
            store_id=str(aid),
            bundle_id=attr.get("bundleId") or ref.bundle_id,
            platform="ios",
            description=main.get("description"),
            store_genres=genres,
            languages=_langs(x.get("locale") for x in locs),
            store_url=f"https://apps.apple.com/app/id{aid}",
            raw={"keywords": main.get("keywords"), "promotional_text": main.get("promotionalText")},
        )


# ---- file Diandian + nhập tay
# -------------------------------------------------------------------------------

DIANDIAN_APP_COLUMNS: dict[str, list[str]] = {
    "name": ["应用名称", "产品名称", "应用", "app name", "app", "name"],
    "store_id": ["应用ID", "包名", "bundle id", "app id", "package name", "store id"],
    "developer": ["开发者", "发行商", "developer", "publisher"],
    "genre": ["分类", "类别", "应用分类", "category", "genre"],
    "description": ["应用描述", "描述", "简介", "description"],
    "rating": ["评分", "rating"],
    "rating_count": ["评分数", "评分人数", "rating count", "ratings"],
    "platform": ["平台", "系统", "platform", "os"],
    "countries": ["国家/地区", "地区", "countries", "country"],
}


class DiandianAppFile:
    """Dòng app trong file xuất Diandian (CSV/Excel). URL trong file không tải (như P5)."""

    source = "diandian"

    def __init__(self, path: Path):
        self.path = Path(path)

    def available(self) -> bool:
        return self.path.is_file()

    def read(self, ref: AppRef) -> AppListing | None:
        from morphospace.ingest.competitor.vendor_import import (
            VendorSpec,
            parse_number,
            read_table,
            resolve_columns,
        )

        rows = read_table(self.path)
        if not rows:
            return None
        cols = resolve_columns(
            list(rows[0]), VendorSpec("diandian-apps", DIANDIAN_APP_COLUMNS, required=("name",))
        )
        want = {x.lower() for x in (ref.store_id, ref.bundle_id) if x}
        for r in rows:
            sid = str(r.get(cols.get("store_id", ""), "") or "").strip()
            if want and sid.lower() not in want:
                continue

            def get(k, r=r):
                v = r.get(cols[k]) if k in cols else None
                return None if v in (None, "") else v

            rating, cnt = parse_number(get("rating")), parse_number(get("rating_count"))
            return AppListing(
                ref=ref,
                name=str(get("name")),
                source=self.source,
                store_id=sid or None,
                bundle_id=sid if ref.platform == "android" else ref.bundle_id,
                platform=ref.platform,
                developer=get("developer"),
                description=get("description"),
                store_genres=[str(get("genre"))] if get("genre") else [],
                rating=rating,
                rating_count=int(cnt) if cnt is not None else None,
                raw={"file": self.path.name, "row": {k: str(r.get(c)) for k, c in cols.items()}},
            )
        return None


@dataclass
class ManualListing:
    """App chưa lên store / không có API: `description` là chuỗi hoặc `@đường-dẫn-tệp`."""

    name: str
    description: str | None = None
    screenshots: Path | None = None  # thư mục ảnh
    icon: Path | None = None
    platform: str | None = None
    images: list[Path] = field(default_factory=list)  # ảnh rời (vd tải lên từ web)
    allow_file: bool = False  # chỉ CLI được đọc `@tệp`; web/API thì không (tránh đọc tệp tuỳ ý như .env)


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:60] or "app"


def _manual_listing(m: ManualListing, max_shots: int) -> AppListing:
    if not m.name or not m.name.strip():
        raise ValueError("app nhập tay cần --name")
    desc = m.description
    if desc and desc.startswith("@") and m.allow_file:
        desc = Path(desc[1:]).expanduser().read_text(encoding="utf-8")
    shots = [p for p in m.images if p.suffix.lower() in IMAGE_EXT]
    if m.screenshots:
        d = Path(m.screenshots)
        if not d.is_dir():
            raise ValueError(f"--screenshots phải là thư mục ảnh: {d}")
        shots += sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    return AppListing(
        ref=None,
        name=m.name.strip(),
        source="manual",
        platform=m.platform,
        description=(desc or "").strip()[:MAX_DESC] or None,
        icon_file=m.icon,
        screenshot_files=shots[:max_shots],
    )


# ---- ghi kho ----------------------------------------------------------------------------------------------


@dataclass
class AddResult:
    app_id: str
    created: bool
    source: str
    messages: list[str] = field(default_factory=list)
    n_media: int = 0


def _store_file(media: MediaStore, path: Path) -> str:
    """Ảnh store vào MediaStore LOCAL (theo sha256); không ghi `creative`."""
    sha, _ = media.put(path)
    return sha


def _fetch_media(cfg, con, app_id: str, lst: AppListing, transport) -> int:
    items: list[tuple[str, int, str | None, Path | None]] = []
    if lst.icon_url or lst.icon_file:
        items.append(("icon", 0, lst.icon_url, lst.icon_file))
    shots_url = lst.screenshot_urls[: cfg.intake.max_screenshots]
    items += [("screenshot", i, u, None) for i, u in enumerate(shots_url)]
    if not shots_url:
        items += [
            ("screenshot", i, None, p)
            for i, p in enumerate(lst.screenshot_files[: cfg.intake.max_screenshots])
        ]
    if not items:
        return 0
    ensure_free(cfg.data_dir, cfg.min_free_gb)  # trước mọi lần tải/chép ảnh
    media = MediaStore(cfg.media_dir, cfg.min_free_gb)
    dl = Downloader(con, media, transport=transport, max_retries=2, source="store")
    rows = []
    try:
        for kind, ordn, url, local in items:
            if local is not None:
                rows.append((app_id, kind, ordn, _store_file(media, Path(local)), None))
                continue
            tmp = dl.download(
                AssetRef(
                    network=lst.source,
                    ext_asset_id=f"{app_id}:{kind}:{ordn}",
                    kind="image",
                    url=url,
                    headers=lst.headers,
                )
            )
            try:
                rows.append((app_id, kind, ordn, _store_file(media, tmp), url))
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        dl.close()
    con.execute("DELETE FROM app_media WHERE app_id = ?", [app_id])
    for r in rows:
        con.execute("INSERT INTO app_media VALUES (?, ?, ?, ?, ?)", list(r))
    return len(rows)


def _upsert_app(con, app_id: str, lst: AppListing, owned: bool | None) -> bool:
    """`owned=None` ⇒ giữ cờ cũ khi app đã có (chạy lại `ms app add` thiếu `--owned` vẫn kéo số liệu)."""
    exists = con.execute("SELECT 1 FROM app WHERE id = ?", [app_id]).fetchone() is not None
    vals = {
        "name": lst.name or None,
        "store_id": lst.store_id,
        "platform": lst.platform,
        "category": lst.store_genres[0] if lst.store_genres else None,
        "bundle_id": lst.bundle_id,
        "store_url": lst.store_url,
        "developer": lst.developer,
        "description": lst.description,
        "store_genres": json.dumps(lst.store_genres, ensure_ascii=False) if lst.store_genres else None,
        "rating": lst.rating,
        "rating_count": lst.rating_count,
        "languages": json.dumps(lst.languages) if lst.languages else None,
        "countries": json.dumps(lst.countries) if lst.countries else None,
        "intake_source": lst.source,
        "owned": bool(owned),
        "intake_raw": json.dumps(lst.raw, ensure_ascii=False, default=str),
    }
    if exists:
        # nguồn khung/thiếu trường không xoá thông tin đã có
        keep = {k: v for k, v in vals.items() if v is not None or k == "intake_source"}
        if owned is None:
            keep.pop("owned")
        sets = ", ".join(f"{k} = ?" for k in keep)
        con.execute(f"UPDATE app SET {sets}, updated_at = now() WHERE id = ?", [*keep.values(), app_id])
    else:
        cols = ", ".join(["id", *vals, "updated_at"])
        marks = ", ".join(["?"] * (len(vals) + 1)) + ", now()"
        con.execute(f"INSERT INTO app ({cols}) VALUES ({marks})", [app_id, *vals.values()])
    return not exists


def default_readers(cfg, ref: AppRef, *, owned: bool, diandian: Path | None, transport) -> list[StoreReader]:
    out: list[StoreReader] = []
    if owned:
        out += [PlayDeveloper(cfg, transport=transport), AppStoreConnect(cfg, transport=transport)]
    out.append(ITunesLookup(cfg, transport=transport))
    if diandian:
        out.append(DiandianAppFile(diandian))
    return out


def add_app(
    cfg,
    con,
    ref: AppRef | None,
    *,
    manual: ManualListing | None = None,
    diandian: Path | None = None,
    owned: bool | None = None,
    readers: list[StoreReader] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> AddResult:
    """Đọc app theo thứ tự nguồn (của mình → iTunes → Diandian → nhập tay) rồi upsert `app` + `app_media`.

    Android không phải của mình, không Diandian, không nhập tay ⇒ `app` khung + thông báo (không đọc HTML
    Play).
    """
    msgs: list[str] = []
    lst: AppListing | None = None
    if ref is not None:
        mine = owned
        if mine is None:  # không nói gì ⇒ theo cờ đã lưu của app này (nếu có)
            prev = con.execute(
                "SELECT owned FROM app WHERE id IN (?, ?) LIMIT 1", [ref.store_id or "", ref.bundle_id or ""]
            ).fetchone()
            mine = bool(prev and prev[0])
        rs = (
            readers
            if readers is not None
            else default_readers(cfg, ref, owned=mine, diandian=diandian, transport=transport)
        )
        if diandian and readers is not None:
            rs = [*rs, DiandianAppFile(diandian)]
        for r in rs:
            if not r.available():
                continue
            lst = r.read(ref)
            if lst is not None:
                break
    if lst is None and manual is not None:
        lst = _manual_listing(manual, cfg.intake.max_screenshots)
        if ref is not None:
            lst.ref, lst.platform = ref, ref.platform
            lst.store_id, lst.bundle_id = ref.store_id, ref.bundle_id
    if lst is None:
        if ref is None:
            raise ValueError("cần link/ID store hoặc --name + --description")
        if ref.platform == "ios":
            raise AppNotFound(
                f"iTunes Lookup không thấy app {ref.store_id or ref.bundle_id} ở "
                f"{', '.join(cfg.intake.countries)} "
                "— kiểm id/country (`--country`) hoặc nhập tay bằng --name/--description"
            )
        msgs.append(PLAY_HINT)
        lst = AppListing(
            ref=ref,
            name=ref.store_id or "",
            source="skeleton",
            store_id=ref.store_id,
            bundle_id=ref.bundle_id,
            platform="android",
        )
    if lst.store_id:
        app_id = lst.store_id
    elif ref is not None and (ref.store_id or ref.bundle_id):
        app_id = ref.store_id or ref.bundle_id
    else:
        app_id = f"manual-{slug(lst.name)}"
    created = _upsert_app(con, app_id, lst, owned)
    n = _fetch_media(cfg, con, app_id, lst, transport)
    if lst.source == "manual" and not lst.description:
        msgs.append("chưa có mô tả: hồ sơ app sẽ kém chính xác — thêm --description")
    return AddResult(app_id, created, lst.source, msgs, n)


def save_upload(cfg, name: str, data_b64: str, max_bytes: int = 3 * 1024 * 1024) -> Path:
    """Ảnh tải lên từ web (base64) → tệp tạm trong kho media (`.tmp`), kiểm đuôi + kích thước."""
    ext = Path(name).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"ảnh phải là png/jpg/webp: {name}")
    raw = base64.b64decode(data_b64, validate=True)
    if len(raw) > max_bytes:
        raise ValueError(f"ảnh {name} quá {max_bytes // 1024 // 1024} MB")
    ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=len(raw))
    d = cfg.media_dir / ".tmp"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"upload-{os.urandom(8).hex()}{ext}"
    out.write_bytes(raw)
    return out


def app_row(con, app_id: str) -> dict[str, Any] | None:
    cur = con.execute("SELECT * FROM app WHERE id = ?", [app_id])
    r = cur.fetchone()
    if r is None:
        return None
    d = dict(zip([c[0] for c in cur.description], r, strict=True))
    for k in ("store_genres", "languages", "countries", "intake_raw"):
        if isinstance(d.get(k), str):
            d[k] = json.loads(d[k])
    return d
