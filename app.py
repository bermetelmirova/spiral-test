"""Web page: upload a spiral photo (or a full test sheet) and get the breakdown.

Runs locally only: nothing is sent anywhere. English and Russian (see i18n.py).

Usage:  .venv/bin/python app.py      then open http://localhost:7860

Layout (answer first, details on demand):
  top:   language switch
  left:  1. add your drawing (upload, tips, examples)
  right: 2. result card (score, gauge, what it means, what to do)
         key signs in plain words, each against the healthy range
         your spirals (clean drawing + where the AI looked, with each spiral's score)
         straight lines (measured only)
         technical details (collapsed): full tables and the report image
"""

import base64
import html
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage pings

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from i18n import LANGUAGES, T  # noqa: E402
from predict import report  # noqa: E402
from spiral.analyze import Analyzer  # noqa: E402

ANALYZER = Analyzer()
# Hosted on a server (Hugging Face sets SPACE_ID; modal_app.py sets
# SPIRAL_HOSTED). Photos are then sent to a server: the privacy text says so,
# and nothing is kept (see below).
HOSTED = bool(os.environ.get("SPACE_ID") or os.environ.get("SPIRAL_HOSTED"))
# `python app.py --share`: Gradio gives a temporary public link (72 h) that
# tunnels to this Mac. Other people's photos then come over the internet.
SHARE = "--share" in sys.argv
PUBLIC = HOSTED or SHARE
MAX_UPLOAD = "20mb"  # phone photos are 2-8 MB; stops huge uploads
# A share link is protected by a team password (user name "team"), read from
# the SPIRAL_PASSWORD environment variable or the git-ignored .share_password
# file. Without one, --share refuses to start.
PASSWORD_FILE = ROOT / ".share_password"


def share_password():
    pw = os.environ.get("SPIRAL_PASSWORD", "").strip()
    if not pw and PASSWORD_FILE.exists():
        pw = PASSWORD_FILE.read_text().strip()
    return pw


AUTH_MESSAGE = "Spiral tremor check · team testing. Ask the team for the password."


def team_auth():
    """("team", password) for a page other people can reach. Refuses a missing
    or short password, so the app is never exposed without one."""
    pw = share_password()
    if len(pw) < 12:
        sys.exit(f"A team password of 12+ characters is needed: put it in {PASSWORD_FILE.name} "
                 "or the SPIRAL_PASSWORD environment variable.")
    return ("team", pw)
KEEP_UPLOADS_S = 1800  # Gradio's copies of uploads/outputs are deleted after 30 min
COLOURS = {"low": ("#2e7d32", "✓"), "unclear": ("#b26a00", "?"), "elevated": ("#c62828", "!")}
SIGN_KEYS = ["wobble", "direction_flips", "wobble_peak", "spacing_irregularity"]


def level(p):
    return "low" if p < 0.35 else ("unclear" if p < 0.65 else "elevated")


def code(lang_name):
    return LANGUAGES.get(lang_name, "en")


# ---- HTML pieces -----------------------------------------------------------

def gauge(p, t):
    pos = min(max(p * 100, 1), 99)
    lv = t["level"]
    return f"""
    <div class="gauge">
      <div class="zone" style="flex:35;background:#2e7d32"></div>
      <div class="zone" style="flex:30;background:#ef9a00"></div>
      <div class="zone" style="flex:35;background:#c62828"></div>
      <div class="marker" style="left:{pos}%"></div>
    </div>
    <div class="gauge-labels"><span>{lv['low']}</span><span>{lv['unclear']}</span><span>{lv['elevated']}</span></div>"""


def result_card(res, t):
    p = res["prob"]
    lv = level(p)
    colour, icon = COLOURS[lv]
    n = len(res["spirals"])
    found = (t["found_many"].format(n=n) if n > 1 else t["found_whole"] if res["whole_image"] else t["found_one"])
    return f"""
    <div class="card result" style="border-top:6px solid {colour}">
      <div class="eyebrow">{t['eyebrow']}</div>
      <div class="score-row">
        <div class="score" style="color:{colour}">{p:.0%}</div>
        <div class="pill" style="background:{colour}"><span aria-hidden="true">{icon}</span> {t['level'][lv]}</div>
      </div>
      {gauge(p, t)}
      <p class="summary">{t['summary'][lv]}</p>
      <p class="muted">{found}</p>
      <div class="next"><b>{t['what_to_do']}</b> {t['advice'][lv]}</div>
    </div>"""


def meter(value, ref):
    """A bar from 0 to 2.5x the healthy median, with the healthy range shaded."""
    top = 2.5 * ref["median"]
    x = lambda v: min(max(v / top * 100, 0), 100)
    lo, hi = x(ref["p10"]), x(ref["p90"])
    return f"""
    <div class="meter">
      <div class="band" style="left:{lo}%;width:{hi - lo}%"></div>
      <div class="dot" style="left:{x(value)}%"></div>
    </div>"""


def signs_card(res, t):
    rows = []
    for key in SIGN_KEYS:
        plain, meaning = t["signs"][key]
        v = float(np.mean([s["features"][key] for s in res["spirals"]]))
        r = ANALYZER.ref[key]
        status = (f"<span class='tag warn'>{t['tag_high']}</span>" if v > r["p90"] else
                  f"<span class='tag ok'>{t['tag_ok']}</span>")
        rows.append(f"""
        <div class="sign">
          <div class="sign-head"><b>{plain}</b>{status}</div>
          <div class="muted small">{meaning} · {t['ratio'].format(x=v / r['median'])}</div>
          {meter(v, r)}
        </div>""")
    return f"""
    <div class="card">
      <h3>{t['signs_title']}</h3>
      <div class="legend muted small"><span class="band-swatch"></span> {t['legend_band']}
        &nbsp;&nbsp;<span class="dot-swatch"></span> {t['legend_dot']}</div>
      {''.join(rows)}
    </div>"""


def overlay(s):
    base = cv2.cvtColor(s["render"], cv2.COLOR_GRAY2BGR)
    if s["heatmap"] is not None:
        heat = cv2.applyColorMap((cv2.resize(s["heatmap"], base.shape[1::-1]) * 255).astype(np.uint8),
                                 cv2.COLORMAP_JET)
        base = cv2.addWeighted(base, 0.72, heat, 0.28, 0)
    return base


def spirals_card(res, t):
    figs = []
    for i, s in enumerate(res["spirals"]):
        lv = level(s["prob"])
        colour, icon = COLOURS[lv]
        if "_png" not in s:  # encode once, reuse when the language changes
            s["_png"] = base64.b64encode(cv2.imencode(".png", overlay(s))[1].tobytes()).decode()
        name = t["spiral_n"].format(i=i + 1)
        figs.append(f"""
        <figure class="spiral">
          <img src="data:image/png;base64,{s['_png']}" alt="{name}">
          <figcaption><b>{name}</b>
            <span class="pill small-pill" style="background:{colour}">{icon} {s['prob']:.0%} {t['level'][lv]}</span>
          </figcaption>
        </figure>""")
    title = t["spirals_title_many"] if len(figs) > 1 else t["spirals_title_one"]
    return f"""
    <div class="card">
      <h3>{title}</h3>
      <p class="muted small">{t['spirals_note']}</p>
      <div class="spiral-grid">{''.join(figs)}</div>
    </div>"""


def lines_card(res, t):
    if not res.get("lines"):
        return ""
    ws = [l["measurements"]["wobble"] for l in res["lines"]]
    top = max(ws) * 1.15 or 1
    rows = "".join(f"""
        <div class="line-row"><span>{t['line_n'].format(j=j + 1)}</span>
          <div class="hbar"><div style="width:{w / top * 100}%"></div></div>
          <span class="muted small">{w:.1f}</span></div>""" for j, w in enumerate(ws))
    return f"""
    <div class="card">
      <h3>{t['lines_title']}</h3>
      <p class="muted small">{t['lines_note']}</p>
      {rows}
    </div>"""


def message_card(title, text):
    return f"<div class='card empty'><h3>{html.escape(title)}</h3><p class='muted'>{html.escape(text)}</p></div>"


def details_md(res, t):
    md = []
    for i, s in enumerate(res["spirals"]):
        ink = t["ink_colour"] if s["ink_mode"] == "colour" else t["ink_dark"]
        md += [t["details_spiral"].format(i=i + 1, p=f"{s['prob']:.0%}", c=f"{s['prob_cnn']:.0%}",
                                          f=f"{s['prob_features']:.0%}", ink=ink),
               "", t["table_head"], "|---|---|---|---|"]
        for f in s["findings"]:
            lo, hi = f["healthy_range"]
            md.append(f"| {t['features'][f['name']]} | {f['value']:.2f} | {f['healthy_median']:.2f} "
                      f"({lo:.2f}–{hi:.2f}) | {t['yes'] if f['flag'] else ''} |")
        md.append("")
    for j, l in enumerate(res.get("lines", [])):
        m = l["measurements"]
        md.append(t["details_line"].format(j=j + 1, w=m["wobble"], d=m["wander"], f=m["direction_flips"]))
    md.append("\n" + t["details_footer"])
    return "\n".join(md)


# ---- rendering -------------------------------------------------------------

def render_results(state, t):
    """The 5 result outputs for the current state, in language t."""
    if state is None:
        return message_card(t["empty_title"], t["empty_text"]), "", "", "", ""
    if state == "error":
        return message_card(t["error_title"], t["error_text"]), "", "", "", ""
    res = state["res"]
    return result_card(res, t), signs_card(res, t), spirals_card(res, t), lines_card(res, t), details_md(res, t)


def header_html(t):
    return f"""
      <div style="text-align:center; margin: 0 0 18px">
        <h1 style="margin:0; font-size:1.9rem">{t['title']}</h1>
        <p class="muted" style="margin:6px 0 0">{t['subtitle']}</p>
      </div>"""


def tips_html(t):
    items = "".join(f"<li>{x}</li>" for x in t["tips"])
    return f"""<div class="card small"><b>{t['tips_title']}</b>
      <ul style="margin:6px 0 0 18px; padding:0">{items}</ul></div>"""


def step_html(text):
    return f"<div class='step'>{text}</div>"


def footer_html(t):
    privacy = t["privacy_hosted"] if PUBLIC else t["privacy_local"]
    return f"<p class='disclaimer'>{t['disclaimer']} {privacy}</p>"


# ---- events ----------------------------------------------------------------

def analyze(image, lang_name):
    t = T[code(lang_name)]
    if image is None:
        return (*render_results(None, t), None, None)
    page = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        res = ANALYZER.run_page(page)
    except ValueError:
        return (*render_results("error", t), None, "error")
    # Draw the report into a temporary folder that is removed straight away:
    # Gradio gets the picture itself, so no copy of anyone's drawing is left here.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.png"
        report(page, res, out)
        report_rgb = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB)
    state = {"res": res}
    return (*render_results(state, t), report_rgb, state)


def switch_language(lang_name, state):
    t = T[code(lang_name)]
    return (header_html(t), step_html(t["step1"]), gr.update(label=t["upload"]), gr.update(value=t["button"]),
            tips_html(t), step_html(t["step2"]), gr.update(label=t["details"]),
            gr.update(label=t["report_label"]), footer_html(t), *render_results(state, t))


CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
.lang {max-width: 220px; margin-left: auto;}
.card {background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
       border-radius: 14px; padding: 20px 22px; margin-bottom: 14px;}
.card h3 {margin: 0 0 8px; font-size: 1.05rem;}
.card p {margin: 6px 0;}
.empty {text-align: center; padding: 48px 22px;}
.eyebrow {text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; opacity: .7;}
.score-row {display: flex; align-items: center; gap: 14px; margin: 4px 0 12px; flex-wrap: wrap;}
.score {font-size: 3.2rem; font-weight: 800; line-height: 1;}
.pill {color: #fff; border-radius: 999px; padding: 5px 14px; font-weight: 700; font-size: .95rem;}
.gauge {position: relative; display: flex; height: 10px; border-radius: 999px; overflow: visible; gap: 2px;}
.gauge .zone {height: 10px; opacity: .85;}
.gauge .zone:first-child {border-radius: 999px 0 0 999px;}
.gauge .zone:nth-child(3) {border-radius: 0 999px 999px 0;}
.gauge .marker {position: absolute; top: -5px; width: 4px; height: 20px; margin-left: -2px;
                background: var(--body-text-color); border-radius: 2px;}
.gauge-labels {display: flex; justify-content: space-between; font-size: .75rem; opacity: .7; margin-top: 4px;}
.summary {font-size: 1.1rem; font-weight: 600; margin-top: 14px !important;}
.muted {opacity: .72;}
.small {font-size: .85rem;}
.next {margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: var(--background-fill-secondary);}
.sign {padding: 12px 0; border-top: 1px solid var(--border-color-primary);}
.sign:first-of-type {border-top: none;}
.sign-head {display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;}
.tag {font-size: .78rem; font-weight: 600; padding: 2px 10px; border-radius: 999px;}
.tag.ok {background: rgba(67,160,71,.18); color: #43a047;}
.tag.warn {background: rgba(239,83,80,.18); color: #ef5350;}
.meter {position: relative; height: 8px; margin-top: 8px; border-radius: 999px;
        background: rgba(128,128,128,.25);}
.meter .band {position: absolute; top: 0; height: 8px; background: rgba(67,160,71,.6); border-radius: 999px;}
.meter .dot {position: absolute; top: -4px; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%;
             background: var(--body-text-color); border: 3px solid var(--block-background-fill);}
.legend {margin-bottom: 4px;}
.band-swatch {display: inline-block; width: 18px; height: 8px; border-radius: 4px; background: rgba(67,160,71,.6);}
.dot-swatch {display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: var(--body-text-color);}
.line-row {display: grid; grid-template-columns: 72px 1fr 36px; align-items: center; gap: 10px; margin: 8px 0;}
.hbar {height: 10px; border-radius: 999px; background: rgba(128,128,128,.25);}
.hbar div {height: 10px; border-radius: 999px; background: #5c6bc0;}
.spiral-grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-top: 10px;}
.spiral {margin: 0;}
.spiral img {width: 100%; aspect-ratio: 1; object-fit: contain; border-radius: 10px; background: #fff;}
.spiral figcaption {display: flex; justify-content: space-between; align-items: center; margin-top: 6px;
                    gap: 6px; flex-wrap: wrap;}
.small-pill {font-size: .78rem; padding: 2px 10px;}
.step {font-weight: 700; font-size: 1.05rem; margin-bottom: 4px;}
.disclaimer {font-size: .85rem; opacity: .75; text-align: center; margin-top: 8px;}
"""

THEME = gr.themes.Soft(primary_hue="indigo", radius_size="lg")
EN = T["en"]

with gr.Blocks(title="Spiral test", delete_cache=(KEEP_UPLOADS_S, KEEP_UPLOADS_S)) as demo:
    state = gr.State(None)
    lang = gr.Radio(list(LANGUAGES), value="English", label="Language · Язык", show_label=False,
                    container=False, elem_classes="lang")
    header = gr.HTML(header_html(EN))
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300):
            step1 = gr.HTML(step_html(EN["step1"]))
            inp = gr.Image(label=EN["upload"], type="numpy", sources=["upload", "clipboard"], height=320)
            btn = gr.Button(EN["button"], variant="primary", size="lg")
            tips = gr.HTML(tips_html(EN))
            examples_slot = gr.Column()
        with gr.Column(scale=6, min_width=340):
            step2 = gr.HTML(step_html(EN["step2"]))
            result = gr.HTML(message_card(EN["empty_title"], EN["empty_text"]))
            signs = gr.HTML()
            spirals = gr.HTML()
            lines_html = gr.HTML()
            with gr.Accordion(EN["details"], open=False) as acc:
                details = gr.Markdown()
                report_img = gr.Image(label=EN["report_label"], type="filepath")
    footer = gr.HTML(footer_html(EN))

    results = [result, signs, spirals, lines_html, details]
    with examples_slot:
        examples = [str(p) for p in [ROOT / "examples/sheets/test_sheet.png", ROOT / "examples/patient_example.jpg",
                                     ROOT / "examples/healthy_example.png"] if p.exists()]
        if examples:
            # Clicking an example puts it in the upload box; the change event below analyses it.
            gr.Examples(examples, inp, label=f"{EN['examples']} · {T['ru']['examples']}")

    btn.click(analyze, [inp, lang], results + [report_img, state])
    inp.change(analyze, [inp, lang], results + [report_img, state])
    lang.change(switch_language, [lang, state],
                [header, step1, inp, btn, tips, step2, acc, report_img, footer] + results)

if __name__ == "__main__":
    # Locally: 127.0.0.1 only, so the page is reachable from this Mac, not the
    # network. On Hugging Face the server must accept outside connections.
    demo.launch(server_name="0.0.0.0" if HOSTED else "127.0.0.1", server_port=7860, share=SHARE, css=CSS,
                theme=THEME, auth=team_auth() if SHARE else None, auth_message=AUTH_MESSAGE,
                max_file_size=MAX_UPLOAD)
