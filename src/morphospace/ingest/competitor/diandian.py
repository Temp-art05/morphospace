"""Diandian (点点数据): file xuất CSV/Excel + thư mục creative người dùng tự tải từ Diandian.

Tên cột thật chưa kiểm với file thật (🖐 R-12) ⇒ bảng ánh xạ mặc định theo tên thường gặp (tiếng Trung + Anh),
bổ sung bằng `[competitor.diandian.column_map]` hoặc `--map`. Không gọi web Diandian; URL trong file chỉ lưu
`media_ref`, không tải.
"""

from __future__ import annotations

import re

from morphospace.ingest.competitor.vendor_import import VendorSpec
from morphospace.ingest.normalize import country_from_name

# Tên nước tiếng Trung (giản thể + vài biến thể phồn thể) → ISO alpha-2.
CN_COUNTRY: dict[str, str] = {
    "美国": "US", "日本": "JP", "韩国": "KR", "中国": "CN", "中国大陆": "CN", "香港": "HK",
    "中国香港": "HK", "台湾": "TW", "中国台湾": "TW", "臺灣": "TW", "澳门": "MO", "越南": "VN",
    "泰国": "TH", "印度尼西亚": "ID", "印尼": "ID", "马来西亚": "MY", "菲律宾": "PH",
    "新加坡": "SG", "印度": "IN", "巴基斯坦": "PK", "孟加拉国": "BD", "德国": "DE", "法国": "FR",
    "英国": "GB", "意大利": "IT", "西班牙": "ES", "葡萄牙": "PT", "荷兰": "NL", "比利时": "BE",
    "瑞士": "CH", "奥地利": "AT", "瑞典": "SE", "挪威": "NO", "丹麦": "DK", "芬兰": "FI",
    "波兰": "PL", "捷克": "CZ", "匈牙利": "HU", "罗马尼亚": "RO", "希腊": "GR", "爱尔兰": "IE",
    "俄罗斯": "RU", "乌克兰": "UA", "土耳其": "TR", "沙特阿拉伯": "SA", "沙特": "SA",
    "阿联酋": "AE", "以色列": "IL", "埃及": "EG", "南非": "ZA", "尼日利亚": "NG", "加拿大": "CA",
    "墨西哥": "MX", "巴西": "BR", "阿根廷": "AR", "智利": "CL", "哥伦比亚": "CO", "秘鲁": "PE",
    "澳大利亚": "AU", "新西兰": "NZ",
}  # fmt: skip

DIANDIAN = VendorSpec(
    name="diandian",
    column_map={
        "ext_id": ["广告ID", "素材ID", "创意ID", "creative id", "ad id", "id"],
        "advertiser": ["广告主", "开发者", "发行商", "advertiser", "developer", "publisher"],
        "app_name": ["应用名称", "产品名称", "应用", "app name", "app"],
        "app_store_id": ["应用ID", "包名", "bundle id", "app id", "package name"],
        "platform": ["平台", "系统", "platform", "os"],
        "first_seen": [
            "首次投放时间",
            "首次发现时间",
            "首次看到",
            "首次出现时间",
            "first seen",
            "start date",
        ],
        "last_seen": ["最后投放时间", "最后发现时间", "最近投放时间", "最后看到", "last seen", "end date"],
        "regions": [
            "投放地区",
            "国家/地区",
            "国家地区",
            "投放国家",
            "地区",
            "countries",
            "regions",
            "country",
        ],
        "ad_format": ["素材类型", "创意类型", "creative type", "format", "type"],
        "est_reach": ["曝光估算", "预估曝光", "曝光量", "展示估算", "impressions", "est impressions"],
        "file": ["素材文件", "文件名", "素材名称", "file", "file name", "creative name"],
        "media_url": ["素材链接", "素材地址", "url", "media url"],
    },
)


def country_codes(text: str) -> tuple[list[str], list[str]]:
    """'美国, 日本 / Germany、VN' → (['US','JP','DE','VN'], tên không nhận ra)."""
    codes: list[str] = []
    unknown: list[str] = []
    for part in re.split(r"[,，、;；/|]", str(text)):
        s = part.strip()
        if not s:
            continue
        code = CN_COUNTRY.get(s) or (country_from_name(s) if s.isascii() else None)
        if code and code not in codes:
            codes.append(code)
        elif not code:
            unknown.append(s)
    return codes, unknown


DIANDIAN = VendorSpec(**{**DIANDIAN.__dict__, "regions": country_codes})


def spec_for(cfg_competitor) -> VendorSpec:
    """Bảng mặc định + cột bổ sung từ `[competitor.diandian.column_map]`."""
    return DIANDIAN.with_overrides(cfg_competitor.diandian_column_map or None)
