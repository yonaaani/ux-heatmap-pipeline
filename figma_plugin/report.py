"""PDF-звіт для клієнта: оцінка макета, карти, проблеми з поясненнями і «було → стало».

Сторінки А4 малюються як картинки (Pillow) і зберігаються одним PDF — без сторонніх бібліотек.
"""
from __future__ import annotations

import io
import os
import time

from PIL import Image, ImageDraw, ImageFont

W, H, M = 1240, 1754, 90          # А4 при 150 dpi, поля
INK, MUTED, LINE = (25, 25, 30), (110, 110, 120), (225, 225, 230)
SEV = {"critical": ((200, 40, 50), "Критично"), "major": ((220, 130, 20), "Важливо"), "minor": ((90, 120, 200), "Порада")}

EXPLAIN = {
    "Дейтеранопія": "Так макет бачать люди з порушенням сприйняття червоного й зеленого (≈ 5 % чоловіків).",
    "Увага за 1 с": "Куди дивляться в першу секунду: червоне — найбільше уваги. Відсотки — частка уваги елемента.",
    "Увага 3–5": "Увага через кілька секунд, коли людина починає читати.",
    "маршрут": "Прогноз порядку погляду: цифри — послідовність фіксацій.",
    "шум": "Де екран найбільш перевантажений кольорами й дрібними деталями.",
    "пальця": "Зелене — легко дотягнутися великим пальцем, червоне — важко.",
    "Елементи": "Елементи макета, які взято до аналізу, з їхніми типами.",
}
CODES = {
    "low_text_contrast": "Текст погано читається: замалий контраст з фоном.",
    "text_contrast_below_apca_full": "Текст читається, але для такого розміру шрифту контраст варто збільшити.",
    "cta_low_attention": "Головну кнопку майже не помічають у першу секунду.",
    "cta_low_color_salience": "Головна кнопка слабо виділяється кольором.",
    "cta_not_most_salient_color": "Інша кнопка яскравіша за головну.",
    "attention_trap": "Декоративний елемент забирає увагу від головної кнопки.",
    "visual_clutter": "Екран перевантажений деталями.",
    "small_tap_target": "Елемент замалий для зручного натискання пальцем.",
    "cta_hard_thumb_zone": "Головна кнопка в зоні, куди важко дотягнутися пальцем.",
    "scanpath_detour": "Погляд довго блукає, перш ніж дійти до головного.",
}


def _font(size, bold=False):
    for name in (("arialbd.ttf", "seguisb.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        p = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        import matplotlib
        p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                         "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(p, size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


F = {k: _font(s, b) for k, (s, b) in {"h1": (46, True), "h2": (30, True), "b": (22, True), "t": (22, False),
                                       "s": (18, False), "big": (54, True)}.items()}


def _wrap(d, text, font, width):
    lines = []
    for par in str(text).split("\n"):
        cur = ""
        for w in par.split(" "):
            t = (cur + " " + w).strip()
            if d.textlength(t, font=font) <= width:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


class _Doc:
    def __init__(self, title):
        self.pages, self.title = [], title
        self.new()

    def new(self):
        self.im = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.im)
        self.pages.append(self.im)
        self.y = M
        self.d.text((M, H - 60), f"UX-аналіз макета · {self.title}", font=F["s"], fill=MUTED)
        self.d.text((W - M, H - 60), str(len(self.pages)), font=F["s"], fill=MUTED, anchor="ra")

    def need(self, h):
        if self.y + h > H - 100:
            self.new()

    def text(self, s, font="t", fill=INK, x=M, width=W - 2 * M, gap=8):
        for line in _wrap(self.d, s, F[font], width):
            self.need(F[font].size + gap)
            self.d.text((x, self.y), line, font=F[font], fill=fill)
            self.y += F[font].size + gap

    def image(self, im, max_w, max_h, x=None):
        k = min(max_w / im.width, max_h / im.height, 1.0 if im.width > max_w else max_w / im.width)
        im = im.convert("RGB").resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        self.need(im.height + 10)
        self.im.paste(im, (x if x is not None else (W - im.width) // 2, self.y))
        self.d.rectangle([x or (W - im.width) // 2, self.y, (x or (W - im.width) // 2) + im.width, self.y + im.height],
                         outline=LINE, width=2)
        self.y += im.height + 10
        return im.size


def _plain_fix(t: str) -> str:
    """«Змінити розмір/позицію [x, y, w, h] [55, 569, 279, 59] → [21, 306, 279, 59]» → зрозуміло для клієнта."""
    import re
    m = re.search(r"\[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\] → \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]", t)
    if not m:
        return t
    x0, y0, w0, h0, x1, y1, w1, h1 = (round(float(v)) for v in m.groups())
    parts = []
    if (w1, h1) != (w0, h0):
        parts.append(f"збільшити з {w0}×{h0} до {w1}×{h1} px" if w1 * h1 > w0 * h0 else f"змінити розмір на {w1}×{h1} px")
    if abs(x1 - x0) > 6 or abs(y1 - y0) > 6:
        parts.append("перемістити " + ("вище" if y1 < y0 - 6 else "нижче" if y1 > y0 + 6 else "по горизонталі"))
    return (", ".join(parts) or "трохи змінити розмір").capitalize() + "."


def _fmt(v, unit=""):
    return "—" if v is None else f"{v:.1f}{unit}".replace(".", ",")


def build_pdf(title: str, scores: dict, issues: list, effect: dict | None, frame: Image.Image,
              maps: list, after: Image.Image | None = None) -> bytes:
    doc = _Doc(title)
    d = doc.d
    # ---- сторінка 1: підсумок
    doc.text("Звіт UX-аналізу макета", "h1")
    doc.text(f"«{title}» · {time.strftime('%d.%m.%Y %H:%M')}", "t", MUTED)
    doc.y += 20
    s, n = scores, scores["issues"]
    verdict = "Добрий макет" if s["overall"] >= 70 else "Є що покращити" if s["overall"] >= 40 else "Потребує уваги"
    tiles = [("Загальна оцінка", f"{_fmt(s['overall'])}/100", verdict),
             ("Чистота макета", f"{_fmt(s['cleanliness'])}/100", "100 — спокійний, не перевантажений екран"),
             ("Увага до головної кнопки", _fmt(s.get("cta_attention_1s"), " %"), "за першу секунду; норма — від 8 %"),
             ("Проблеми", str(n["critical"] + n["major"] + n["minor"]),
              f"критичних {n['critical']} · важливих {n['major']} · порад {n['minor']}")]
    tw = (W - 2 * M - 30) // 2
    for i, (a, b, c) in enumerate(tiles):
        x, y = M + (i % 2) * (tw + 30), doc.y + (i // 2) * 170
        d.rounded_rectangle([x, y, x + tw, y + 150], 18, fill=(246, 246, 248))
        d.text((x + 24, y + 18), a, font=F["s"], fill=MUTED)
        d.text((x + 24, y + 44), b, font=F["big"], fill=INK)
        d.text((x + 24, y + 112), c, font=F["s"], fill=MUTED)
    doc.y += 350
    doc.text("Макет", "h2")
    doc.image(frame, W - 2 * M, H - doc.y - 160)

    # ---- карти
    doc.new()
    doc.text("Як люди побачать макет", "h1")
    doc.text("Прогноз зроблено моделями, навченими на реальних даних айтрекінгу (куди дивилися люди).", "t", MUTED)
    doc.y += 10
    cw = (W - 2 * M - 30) // 2
    col, row_top, row_h = 0, doc.y, 0
    for name, im in maps:
        short = name.split("·", 1)[-1].strip()
        expl = next((v for k, v in EXPLAIN.items() if k.lower() in name.lower()), "")
        k = min(cw / im.width, 520 / im.height)
        ih = int(im.height * k)
        block = ih + 110
        if col == 0:
            doc.y = row_top
            doc.need(block)
            row_top = doc.y
        x = M + col * (cw + 30)
        im2 = im.convert("RGB").resize((max(1, int(im.width * k)), ih), Image.LANCZOS)
        doc.im.paste(im2, (x, row_top))
        doc.d.text((x, row_top + ih + 10), short, font=F["b"], fill=INK)
        yy = row_top + ih + 40
        for line in _wrap(doc.d, expl, F["s"], cw)[:3]:
            doc.d.text((x, yy), line, font=F["s"], fill=MUTED)
            yy += 24
        row_h = max(row_h, block)
        col = 1 - col
        if col == 0:
            row_top += row_h + 20
            row_h = 0
    doc.y = row_top + row_h + 20

    # ---- проблеми
    doc.new()
    doc.text("Що знайдено і чому це важливо", "h1")
    doc.y += 10
    order = {"critical": 0, "major": 1, "minor": 2}
    for it in sorted(issues, key=lambda i: order.get(i["severity"], 3)):
        colr, lab = SEV.get(it["severity"], (MUTED, it["severity"]))
        doc.need(120)
        d = doc.d
        d.rounded_rectangle([M, doc.y, M + 150, doc.y + 34], 17, fill=colr)
        d.text((M + 75, doc.y + 17), lab, font=F["s"], fill="white", anchor="mm")
        why = CODES.get(it["code"])
        if why:
            d.text((M + 170, doc.y + 6), why, font=F["b"], fill=INK)
        doc.y += 46
        doc.text(it["message"], "t", INK, x=M + 20, width=W - 2 * M - 20)
        if it.get("fix_text"):
            doc.text("Рекомендація: " + _plain_fix(it["fix_text"]), "t", (20, 110, 70), x=M + 20, width=W - 2 * M - 20)
        if it.get("advice_only"):
            doc.text("Рішення за дизайнером: " + it["advice_only"], "s", MUTED, x=M + 20, width=W - 2 * M - 20)
        doc.y += 14
        doc.d.line([M, doc.y, W - M, doc.y], fill=LINE, width=2)
        doc.y += 16

    # ---- було → стало
    if effect:
        doc.new()
        doc.text("Було → стало", "h1")
        doc.text("Безпечні виправлення застосовано до копії макета, і весь аналіз виконано ще раз.", "t", MUTED)
        doc.y += 14
        b, a = effect["before"], effect["after"]
        rows = [("Загальна оцінка", b["overall"], a["overall"], "/100"),
                ("Чистота макета", b["cleanliness"], a["cleanliness"], "/100"),
                ("Увага до головної кнопки (1 с)", b.get("cta_attention_1s"), a.get("cta_attention_1s"), " %"),
                ("Контраст кнопки з фоном (ΔE00)", b.get("cta_delta_e00"), a.get("cta_delta_e00"), ""),
                ("Критичних проблем", b["issues"]["critical"], a["issues"]["critical"], ""),
                ("Важливих проблем", b["issues"]["major"], a["issues"]["major"], "")]
        for name, x0, x1, u in rows:
            doc.need(50)
            doc.d.text((M, doc.y), name, font=F["t"], fill=INK)
            t = f"{_fmt(x0, u) if isinstance(x0, float) else x0}  →  {_fmt(x1, u) if isinstance(x1, float) else x1}"
            doc.d.text((W - M, doc.y), t, font=F["b"], fill=INK, anchor="ra")
            doc.y += 40
            doc.d.line([M, doc.y - 8, W - M, doc.y - 8], fill=LINE, width=1)
    # ---- методика
    doc.y += 30
    doc.need(300)
    doc.text("Як отримано результати", "h2")
    doc.text("• Увага — нейромережі TempSAL і TranSalNet, донавчені на айтрекінгу UEyes; маршрут — пошук найпомітніших "
             "місць із гасінням переглянутих.\n• Кольори — контраст тексту APCA, різниця кольорів CIEDE2000, симуляція "
             "порушень кольоросприйняття (матриці Мачадо).\n• Шум — метод Розенгольц (Feature Congestion, Subband "
             "Entropy).\n• Зручність — закони Фіттса й Хіка, модель зони великого пальця.\nЦе прогноз, а не "
             "вимірювання на людях: він допомагає знайти слабкі місця до тестування з користувачами.", "s", MUTED)
    buf = io.BytesIO()
    doc.pages[0].save(buf, "PDF", resolution=150, save_all=True, append_images=doc.pages[1:])
    return buf.getvalue()
