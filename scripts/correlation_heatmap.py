"""Portable, self-contained SVG heatmaps with pair-level support tooltips."""

from html import escape

import numpy as np

GROUPS = {
    "pair": "用户与商品",
    "user": "用户",
    "item": "商品",
    "cat": "类目",
    "uc": "用户与类目",
}
NAMES = {
    "pair_views_7d": "浏览次数",
    "pair_view_hours_7d": "浏览小时数",
    "pair_cart_7d": "是否加购",
    "pair_recency_h": "最近交互间隔",
    "pair_favorites_7d": "收藏次数",
    "pair_carts_7d": "加购次数",
    "pair_bought_7d": "是否购买",
    "pair_active_days_7d": "交互天数",
    "pair_cart_recency_h": "最近加购间隔",
    "user_active_days_7d": "用户活跃天数",
    "user_buy_share_7d": "购买行为占比",
    "user_recency_h": "用户最近活跃间隔",
    "user_buy_days_7d": "用户购买天数",
    "user_events_7d": "用户交互总次数",
    "user_items_7d": "交互商品数",
    "user_cats_7d": "交互类目数",
    "user_buys_7d": "用户购买次数",
    "user_cart_items_7d": "加购商品数",
    "item_users_7d": "商品交互人数",
    "item_buyer_share_7d": "商品买家占比",
    "item_repeat_share_7d": "商品复购买家占比",
    "item_views_7d": "商品浏览次数",
    "item_buyers_7d": "商品购买人数",
    "item_cart_users_7d": "商品加购人数",
    "cat_events_7d": "类目交互总次数",
    "cat_buyer_share_7d": "类目买家占比",
    "cat_item_count_7d": "类目商品数",
    "cat_users_7d": "类目交互人数",
    "cat_buyers_7d": "类目购买人数",
    "uc_event_share_7d": "用户类目交互占比",
    "uc_cart_items_7d": "类目内加购商品数",
    "uc_buy_days_7d": "类目内购买天数",
    "uc_items_7d": "类目内交互商品数",
    "uc_recency_h": "类目内最近交互间隔",
}
INK = "#102e42"
GRAY = "#475e70"
TEAL = "#006b64"


def color(r):
    if np.isnan(r):
        return "#d5dce2"
    end = (0, 95, 101) if r >= 0 else (176, 65, 24)
    rgb = [
        round(v + (w - v) * abs(r)) for v, w in zip((243, 246, 249), end, strict=True)
    ]
    return "#%02x%02x%02x" % tuple(rgb)


def render(level, fields, r, n, rows, cutoff, threshold):
    """Numbers on both axes follow the source table's feature order."""
    small = level == "user"
    step = 76 if small else 40
    left, top = 238, 192
    side = len(fields) * step
    w, h = left + side + 42, top + side + 112
    title = "用户特征相关性" if small else "用户商品候选特征相关性"
    unit = "位活跃用户" if small else "条用户商品候选"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" '
        'font-family="PingFang SC, Hiragino Sans GB, Microsoft YaHei, sans-serif">',
        f"<title>{title}</title>",
        "<desc>窗口 A 的 Pearson 相关系数。每格的提示文字包含字段名和共同有效记录数。</desc>",
    ]

    def box(x, y, width, height, fill):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>'
        )

    def text(x, y, value, size=16, fill=INK, anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    box(0, 0, w, h, "white")
    box(35, 28, 5, 32, TEAL)
    text(54, 54, title, 29, INK, "start", 700)
    text(36, 92, f"训练窗口 A   /   截点 {cutoff}   /   {rows:,} {unit}", 17, GRAY)
    text(w - 44, 39, "Pearson r", 16, GRAY, "end", 600)
    for k in range(101):
        box(w - 347 + 3 * k, 54, 3.1, 12, color(k / 50 - 1))
    for k, label in enumerate(["−1", "−0.5", "0", "+0.5", "+1"]):
        text(w - 346 + 74 * k, 88, label, 14, GRAY, "middle")
    text(36, top - 13, "特征", 16, GRAY)
    text(left - 16, top - 13, "编号", 15, GRAY, "end")
    groups = [name.split("_", 1)[0] for name in fields]
    edges = (
        [0]
        + [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
        + [len(fields)]
    )
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        fill = "#e1f0ee" if not k % 2 else "#e5edf6"
        box(left + a * step, 116, (b - a) * step - 2, 36, fill)
        text(left + (a + b) * step / 2, 141, GROUPS[groups[a]], 17, INK, "middle", 600)
        box(35, top + a * step, 5, (b - a) * step - 2, TEAL if not k % 2 else "#486f9c")

    for i, field in enumerate(fields):
        mid = top + (i + 0.5) * step
        num = f"{i+1:02}"
        text(left + (i + 0.5) * step, top - 13, num, 16, GRAY, "middle")
        text(left - 16, mid + 6, num, 15, GRAY, "end")
        text(51, mid + 6, NAMES[field], 17 if small else 16, INK)
        for j, other in enumerate(fields):
            x, y = left + j * step, top + i * step
            v = r[i, j]
            label = f"{v:.4f}" if np.isfinite(v) else "未定义"
            tooltip = f"{field} × {other}  |  r = {label}  |  n = {n[i, j]:,}"
            parts.append(f"<g><title>{escape(tooltip)}</title>")
            box(x, y, step - 1, step - 1, color(v) if i != j else "#e2e9ee")
            if i == j:
                text(x + step / 2, mid + 5, num, 14, GRAY, "middle")
            elif np.isnan(v):
                text(x + step / 2, mid + 5, "NA", 14, GRAY, "middle", 600)
            elif small or abs(v) >= 0.5:
                value = f"{v:.2f}" if small else f"{v:.3f}".replace("0.", ".")
                if value == "-0.00":
                    value = "0.00"
                text(
                    x + step / 2,
                    mid + (7 if small else 5),
                    value,
                    19 if small else 12,
                    "white" if abs(v) >= 0.60 else INK,
                    "middle",
                    600,
                )
            if i != j and abs(v) >= threshold:
                parts.append(
                    f'<rect x="{x+2}" y="{y+2}" width="{step-5}" '
                    f'height="{step-5}" fill="none" stroke="#ffd577" '
                    'stroke-width="2.5"/>'
                )
            parts.append("</g>")
    for a in edges[1:-1]:
        box(left + a * step - 2, top, 3, side, "#9fb1be")
        box(left, top + a * step - 2, side, 3, "#9fb1be")
    high = int(np.triu(np.abs(r) >= threshold, 1).sum())
    text(
        36,
        h - 66,
        f"金框标出 |r| ≥ {threshold:.2f} 的 {high} 对特征。对角线为行列编号，NA 表示无法计算。",
        17,
        INK,
        "start",
        600,
    )
    note = "所有非对角格均显示系数或 NA。" if small else "仅在 |r| ≥ 0.50 时标注系数。"
    text(
        36,
        h - 32,
        note + "在浏览器中悬停可查看字段名、系数与共同有效记录数。",
        16,
        GRAY,
    )
    return "\n".join(parts + ["</svg>"]) + "\n"
