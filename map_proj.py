#!/usr/bin/env python3
"""每日地图投影画：每天换一种地图投影渲染世界地图。

投影轮换：墨卡托、等距圆柱、罗宾逊、摩尔威德、正射投影；
中心经度（正射投影另含中心纬度）由日期种子决定。
陆地数据：Natural Earth 110m（公开数据）。
"""
import hashlib, json, math, os, re, urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CST = timezone(timedelta(hours=8))
W, H = 1200, 800
MAP_H = 720  # 地图区高度，底部 80px 为标注条
OCEAN = (10, 38, 74)
LAND = (63, 163, 77)
LAND_EDGE = (38, 110, 52)
GRAT = (52, 96, 140)
BAR = (8, 24, 44)
TEXT = (235, 242, 248)
SUB = (160, 185, 205)

# 罗宾逊投影标准系数表（纬度 0..90，每 5°：X, Y）
ROB = [
    (1.0000, 0.0000), (0.9986, 0.0620), (0.9954, 0.1240), (0.9900, 0.1860),
    (0.9822, 0.2480), (0.9730, 0.3100), (0.9600, 0.3720), (0.9427, 0.4340),
    (0.9216, 0.4958), (0.8962, 0.5571), (0.8679, 0.6176), (0.8350, 0.6769),
    (0.7986, 0.7346), (0.7597, 0.7903), (0.7186, 0.8435), (0.6732, 0.8936),
    (0.6213, 0.9394), (0.5722, 0.9761), (0.5322, 1.0000),
]

def rob_xy(lat_deg):
    a = min(abs(lat_deg), 90.0)
    i = min(int(a // 5), 17)
    f = (a - i * 5) / 5.0
    x = ROB[i][0] + (ROB[i + 1][0] - ROB[i][0]) * f
    y = ROB[i][1] + (ROB[i + 1][1] - ROB[i][1]) * f
    return x, (y if lat_deg >= 0 else -y)

def moll_theta(lat_rad):
    s = math.pi * math.sin(lat_rad)
    th = lat_rad
    for _ in range(12):
        d = (2 * th + math.sin(2 * th) - s) / (2 + 2 * math.cos(2 * th))
        th -= d
        if abs(d) < 1e-10:
            break
    return th

PROJECTIONS = [
    ("墨卡托", "Mercator"),
    ("等距圆柱", "Equirectangular"),
    ("罗宾逊", "Robinson"),
    ("摩尔威德", "Mollweide"),
    ("正射投影", "Orthographic"),
]

def project(kind, lon_rel, lat, lat0=0.0):
    """lon_rel: 相对中心经度的经度（度，-180..180）；lat: 纬度（度）。返回 (x, y, visible)。"""
    lam = math.radians(lon_rel)
    phi = math.radians(max(-89.9, min(89.9, lat)))
    if kind == 0:  # Mercator
        phi = max(-math.radians(85), min(math.radians(85), phi))
        return lam, math.log(math.tan(math.pi / 4 + phi / 2)), True
    if kind == 1:  # Equirectangular
        return lam, phi, True
    if kind == 2:  # Robinson
        rx, ry = rob_xy(lat)
        return 0.8487 * rx * lam, 1.3523 * ry, True
    if kind == 3:  # Mollweide
        th = moll_theta(phi)
        return (2 * math.sqrt(2) / math.pi) * lam * math.cos(th), math.sqrt(2) * math.sin(th), True
    # Orthographic
    phi0 = math.radians(lat0)
    cosc = math.sin(phi0) * math.sin(phi) + math.cos(phi0) * math.cos(phi) * math.cos(lam)
    x = math.cos(phi) * math.sin(lam)
    y = math.cos(phi0) * math.sin(phi) - math.sin(phi0) * math.cos(phi) * math.cos(lam)
    return x, y, cosc > 0

# 各投影的坐标范围（x 半宽，y 半高），用于等比缩放
EXTENTS = {
    0: (math.pi, math.log(math.tan(math.pi / 4 + math.radians(85) / 2))),
    1: (math.pi, math.pi / 2),
    2: (0.8487 * math.pi, 1.3523),
    3: (2 * math.sqrt(2), math.sqrt(2)),
    4: (1.0, 1.0),
}

def load_land():
    url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
    req = urllib.request.Request(url, headers={"User-Agent": "daily-map-projection/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode())
    polys = []
    for f in data["features"]:
        g = f["geometry"]
        if g["type"] == "Polygon":
            polys.append(g["coordinates"])
        elif g["type"] == "MultiPolygon":
            polys.extend(g["coordinates"])
    return polys

def unwrap_ring(ring, lon0):
    """把环的经度转成相对 lon0 且连续（相邻差 ≤180）。"""
    out = []
    prev = None
    for lon, lat in ring:
        rel = ((lon - lon0 + 180) % 360) - 180
        if prev is not None:
            while rel - prev > 180:
                rel -= 360
            while rel - prev < -180:
                rel += 360
        out.append((rel, lat))
        prev = rel
    return out

def clip_lon(ring, lo, hi):
    """Sutherland–Hodgman：按经度区间裁剪环。"""
    def clip_edge(pts, keep, inter):
        if not pts:
            return pts
        out = []
        prev = pts[-1]
        for cur in pts:
            if keep(cur):
                if not keep(prev):
                    out.append(inter(prev, cur))
                out.append(cur)
            elif keep(prev):
                out.append(inter(prev, cur))
            prev = cur
        return out
    def inter_at(x):
        def f(a, b):
            t = (x - a[0]) / (b[0] - a[0]) if b[0] != a[0] else 0.0
            return (x, a[1] + t * (b[1] - a[1]))
        return f
    pts = clip_edge(ring, lambda p: p[0] >= lo, inter_at(lo))
    pts = clip_edge(pts, lambda p: p[0] <= hi, inter_at(hi))
    return pts

def ring_pieces(ring, lon0):
    """生成相对经度下裁剪到 [-180,180] 的环片段（处理跨边）。"""
    u = unwrap_ring(ring, lon0)
    pieces = []
    for shift in (-360, 0, 360):
        shifted = [(x + shift, y) for x, y in u]
        c = clip_lon(shifted, -180, 180)
        if len(c) >= 3:
            pieces.append(c)
    return pieces

def font(size):
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def render(kind, lon0, lat0, polys):
    img = Image.new("RGB", (W, H), OCEAN)
    d = ImageDraw.Draw(img)
    ex, ey = EXTENTS[kind]
    scale = min((W - 40) / (2 * ex), (MAP_H - 40) / (2 * ey))
    cx, cy = W / 2, MAP_H / 2

    def px(x, y):
        return (cx + x * scale, cy - y * scale)

    def proj_px(lon_rel, lat):
        x, y, vis = project(kind, lon_rel, lat, lat0)
        return px(x, y), vis

    # 正射投影：先画地球圆盘
    if kind == 4:
        r = scale
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(14, 52, 96), outline=GRAT, width=2)

    # 经纬网
    def draw_line(pts_ll):
        seg = []
        for lon_rel, lat in pts_ll:
            p, vis = proj_px(lon_rel, lat)
            if vis:
                seg.append(p)
            else:
                if len(seg) > 1:
                    d.line(seg, fill=GRAT, width=1)
                seg = []
        if len(seg) > 1:
            d.line(seg, fill=GRAT, width=1)

    for lon in range(-180, 181, 15):
        draw_line([(lon, la) for la in np.arange(-90, 90.1, 2.0)])
    for lat in range(-75, 76, 15):
        draw_line([(lo, lat) for lo in np.arange(-180, 180.1, 2.0)])

    # 陆地（外环填陆地色，内环为湖泊填海洋色）
    for poly in polys:
        for ri, ring in enumerate(poly):
            fill = LAND if ri == 0 else ((14, 52, 96) if kind == 4 else OCEAN)
            if kind == 4:
                pts = []
                any_vis = False
                for lon, lat in ring:
                    rel = ((lon - lon0 + 180) % 360) - 180
                    x, y, vis = project(kind, rel, lat, lat0)
                    if vis:
                        any_vis = True
                    else:
                        n = math.hypot(x, y) or 1.0
                        x, y = x / n, y / n  # 钳到临边圆
                    pts.append(px(x, y))
                if any_vis and len(pts) >= 3:
                    d.polygon(pts, fill=fill, outline=LAND_EDGE)
            else:
                for piece in ring_pieces(ring, lon0):
                    pts = [proj_px(lo, la)[0] for lo, la in piece]
                    if len(pts) >= 3:
                        d.polygon(pts, fill=fill, outline=LAND_EDGE)

    # 标注条
    d.rectangle([0, MAP_H, W, H], fill=BAR)
    d.rectangle([0, MAP_H, W, MAP_H + 3], fill=(63, 185, 80))
    name_cn, name_en = PROJECTIONS[kind]
    today = datetime.now(CST).date()
    center = f"中心经度 {lon0:.0f}°" + (f"，中心纬度 {lat0:.0f}°" if kind == 4 else "")
    label = name_cn if name_cn.endswith("投影") else name_cn + "投影"
    d.text((28, MAP_H + 16), f"{label} · {name_en}", font=font(30), fill=TEXT)
    d.text((28, MAP_H + 52), f"{today.isoformat()} · {center} · 陆地数据 Natural Earth", font=font(19), fill=SUB)
    d.text((W - 28, MAP_H + 16), "每日地图投影画", font=font(24), fill=SUB, anchor="ra")
    return img

def main():
    today = datetime.now(CST).date()
    seed = int(hashlib.sha256(today.isoformat().encode()).hexdigest()[:12], 16)
    kind = seed % 5
    lon0 = float((seed >> 8) % 360 - 180)
    lat0 = float((seed >> 16) % 81 - 40)
    polys = load_land()
    img = render(kind, lon0, lat0, polys)
    out_dir = f"maps/{today:%Y}/{today:%m}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{today.isoformat()}.jpg"
    img.save(path, quality=88)

    name_cn, name_en = PROJECTIONS[kind]
    readme = open("README.md", encoding="utf-8").read()
    label = name_cn if name_cn.endswith("投影") else name_cn + "投影"
    block = (f"<!-- TODAY:START -->\n![{today.isoformat()} {label}]({path})\n\n"
             f"{today.isoformat()} · {label}（{name_en}）· 中心经度 {lon0:.0f}°\n<!-- TODAY:END -->")
    if "<!-- TODAY:START -->" in readme:
        readme = re.sub(r"<!-- TODAY:START -->.*?<!-- TODAY:END -->", block, readme, flags=re.S)
    arch = []
    for root, _, files in os.walk("maps"):
        for fn in files:
            if fn.endswith(".jpg"):
                arch.append(os.path.join(root, fn).replace(os.sep, "/"))
    arch_lines = "\n".join(f"- [{p.split('/')[-1][:-4]}]({p})" for p in sorted(arch, reverse=True))
    if "<!-- ARCHIVE:START -->" in readme:
        readme = re.sub(r"<!-- ARCHIVE:START -->.*?<!-- ARCHIVE:END -->",
                        f"<!-- ARCHIVE:START -->\n{arch_lines}\n<!-- ARCHIVE:END -->", readme, flags=re.S)
    open("README.md", "w", encoding="utf-8").write(readme)
    print(f"{today}: {name_cn} lon0={lon0} lat0={lat0} -> {path}")

if __name__ == "__main__":
    main()
