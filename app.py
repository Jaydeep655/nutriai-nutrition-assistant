"""NutriAI: food photo recognition, a daily intake tracker and a nutrition chatbot.

Run: python app.py
"""
import csv
import os
from pathlib import Path

import gradio as gr

from classifier import classify

with open(Path(__file__).parent / "nutrition.csv", newline="") as f:
    NUTRITION = {r["food"]: {k: float(v) for k, v in r.items() if k != "food"} for r in csv.DictReader(f)}
CHOICES = [(name.replace("_", " ").capitalize(), name) for name in NUTRITION]
# General adult reference values, used only to give the totals some context
DAILY = {"calories": 2000, "protein_g": 50, "carbs_g": 275, "fat_g": 78}
NAMES = {"calories": "Calories", "protein_g": "Protein", "carbs_g": "Carbs", "fat_g": "Fat"}
UNITS = {"calories": " kcal", "protein_g": " g", "carbs_g": " g", "fat_g": " g"}


def pretty(food):
    return food.replace("_", " ")


def totals(log):
    return {k: sum(item[k] for item in log) for k in DAILY}


def totals_html(log):
    t = totals(log)
    rows = []
    for k in DAILY:
        share = t[k] / DAILY[k]
        over = " over" if share > 1 else ""
        rows.append(
            f'<div class="nut-row"><div class="nut-head"><span>{NAMES[k]}</span>'
            f'<span class="nut-val">{t[k]:.0f}{UNITS[k]} <small>{share:.0%} of {DAILY[k]}{UNITS[k]}</small></span></div>'
            f'<div class="nut-meter{over}" role="img" aria-label="{NAMES[k]} {share:.0%} of daily reference">'
            f'<span style="width:{min(share, 1):.1%}"></span></div></div>')
    empty = '<p class="nut-empty">Nothing logged yet. Analyse a photo or pick a food, then add it.</p>' if not log else ""
    return f'<div class="nut-card">{empty}{"".join(rows)}</div>'


def log_tables(log):
    items = [[pretty(i["food"]), i["grams"]] + [round(i[k], 1) for k in DAILY] for i in log]
    return items, totals_html(log)


def analyse(image):
    if image is None:
        raise gr.Error("Upload a food photo first.")
    preds = classify(image)
    note = "" if preds[0][1] >= 0.5 else "\n\nI'm not very sure about this one. Please check the food below."
    return {pretty(n): p for n, p in preds}, gr.update(value=preds[0][0]), describe(preds[0][0]) + note


def describe(food):
    n = NUTRITION[food]
    return (f"**{pretty(food).capitalize()}**, approximate values per 100 g: {n['calories']:.0f} kcal, "
            f"{n['protein_g']:g} g protein, {n['carbs_g']:g} g carbs, {n['fat_g']:g} g fat")


def add_food(food, grams, log):
    if not food:
        raise gr.Error("Analyse a photo or choose a food first.")
    if not grams or grams <= 0:
        raise gr.Error("Enter a portion size above 0 g.")
    log = log + [{"food": food, "grams": grams, **{k: v * grams / 100 for k, v in NUTRITION[food].items()}}]
    return (log, *log_tables(log))


def clear():
    return ([], *log_tables([]))


def reply(message, log):
    msg = message.lower()
    food = next((f for f in sorted(NUTRITION, key=len, reverse=True) if pretty(f) in msg), None)
    if food:
        return describe(food) + "."
    if not log:
        return "Your log is empty. Add a food first, or ask about a dish, for example: how much protein is in ramen?"
    t = totals(log)
    if any(w in msg for w in ("balance", "recommend", "suggest", "healthy", "should i")):
        kcal = t["protein_g"] * 4 + t["carbs_g"] * 4 + t["fat_g"] * 9
        share = {"protein": t["protein_g"] * 4 / kcal, "carbs": t["carbs_g"] * 4 / kcal, "fat": t["fat_g"] * 9 / kcal}
        split = ", ".join(f"{v:.0%} {k}" for k, v in share.items())
        tips = []
        if share["protein"] < 0.10:
            tips.append("Protein is on the low side: lentils, eggs, fish, tofu or yoghurt would help.")
        if share["fat"] > 0.35:
            tips.append("Fat is on the high side: try something grilled or steamed next.")
        if share["carbs"] > 0.65:
            tips.append("Carbs dominate: add vegetables and a protein source.")
        return f"Your calories so far are {split}. " + (" ".join(tips) or "That is within common adult ranges.")
    for words, k in ((("calorie", "kcal", "energy"), "calories"), (("protein",), "protein_g"),
                     (("carb",), "carbs_g"), (("fat",), "fat_g")):
        if any(w in msg for w in words):
            return f"{NAMES[k]} so far: {t[k]:.0f}{UNITS[k]}, about {t[k] / DAILY[k]:.0%} of a {DAILY[k]}{UNITS[k]} daily reference."
    return "I can answer questions about your calories, protein, carbs, fat and meal balance, or about any of the 101 dishes I know."


def chat(message, history, log):
    if not message.strip():
        return "", history
    return "", history + [(message, reply(message, log))]


CSS = """
:root { --nut-accent: #047857; }
.dark { --nut-accent: #34D399; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.nut-hero { padding: 8px 0 20px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 8px; }
.nut-hero .project { color: var(--nut-accent); font-weight: 500; font-size: 0.875rem; margin: 0 0 8px; }
.nut-hero h1 { font-size: clamp(1.75rem, 3.2vw, 2.4rem); font-weight: 700; letter-spacing: -0.02em; line-height: 1.15;
  color: var(--body-text-color); margin: 0 0 10px; }
.nut-hero .lede { font-size: 1.0625rem; color: var(--body-text-color-subdued); max-width: 68ch; margin: 0 0 14px; }
.nut-tags { display: flex; flex-wrap: wrap; gap: 8px; list-style: none; padding: 0; margin: 0; }
.nut-tags li { font-size: 0.8125rem; font-weight: 500; color: var(--body-text-color); background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
  border-radius: 999px; padding: 3px 11px; margin: 0; }
.nut-step { font-size: 1.05rem; font-weight: 600; color: var(--body-text-color); margin: 4px 0 2px; }
.nut-hint { font-size: 0.875rem; color: var(--body-text-color-subdued); margin: 0 0 6px; }
.nut-card { background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 16px 18px; }
.nut-row + .nut-row { margin-top: 14px; }
.nut-head { display: flex; justify-content: space-between; gap: 12px; font-size: 0.95rem; color: var(--body-text-color); font-weight: 500; }
.nut-val { font-variant-numeric: tabular-nums; }
.nut-val small { color: var(--body-text-color-subdued); font-weight: 400; margin-left: 6px; }
.nut-meter { height: 8px; background: var(--border-color-primary); border-radius: 999px; overflow: hidden; margin-top: 6px; }
.nut-meter > span { display: block; height: 100%; background: var(--nut-accent); border-radius: 999px; }
.nut-meter.over > span { background: #C2410C; }
.nut-empty { color: var(--body-text-color-subdued); font-size: 0.95rem; margin: 0 0 12px; }
.nut-footer { display: flex; flex-wrap: wrap; gap: 8px 24px; border-top: 1px solid var(--border-color-primary); padding-top: 16px;
  margin-top: 12px; font-size: 0.875rem; color: var(--body-text-color-subdued); }
.nut-footer a { color: var(--body-text-color); font-weight: 500; text-underline-offset: 3px; }
footer { display: none !important; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#F8FAFC",
    body_background_fill_dark="#0B1220",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#94A3B8",
    block_border_color="#E2E8F0",
    button_primary_background_fill="#047857",
    button_primary_background_fill_hover="#065F46",
    button_primary_text_color="#FFFFFF",
    button_large_radius="10px",
)

HERO = """
<header class="nut-hero">
  <p class="project">Computer vision and nutrition</p>
  <h1>Snap a meal, see what is in it</h1>
  <p class="lede">A Vision Transformer recognises the dish from a photo. Log your portion to track today's
  calories and macros, then ask the assistant about your day.</p>
  <ul class="nut-tags" aria-label="Built with"><li>Vision Transformer</li><li>Food-101</li><li>ONNX Runtime</li>
  <li>Gradio</li><li>Docker</li></ul>
</header>
"""

FOOTER = """
<div class="nut-footer"><span>Built by Jaydeep Dandiwala</span>
<a href="https://github.com/Jaydeep655/nutriai-nutrition-assistant" target="_blank" rel="noopener">Source code on GitHub</a>
<a href="https://github.com/Jaydeep655" target="_blank" rel="noopener">More projects</a></div>
"""


def step(title, hint):
    return gr.HTML(f'<p class="nut-step">{title}</p><p class="nut-hint">{hint}</p>')


with gr.Blocks(title="NutriAI: nutrition assistant", theme=THEME, css=CSS) as demo:
    gr.HTML(HERO)
    log_state = gr.State([])
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            step("1. Analyse a meal photo", "Upload or take a photo of one dish. It knows 101 common dishes.")
            photo = gr.Image(type="pil", label="Meal photo", height=280, sources=["upload", "webcam", "clipboard"])
            analyse_btn = gr.Button("Analyse photo", variant="primary", size="lg")
            guesses = gr.Label(label="Best matches", num_top_classes=3)
            info = gr.Markdown()
            step("2. Log your portion", "Correct the dish if needed, or pick one without a photo.")
            with gr.Row():
                food = gr.Dropdown(CHOICES, label="Dish", value=None, scale=3)
                grams = gr.Number(value=200, label="Portion in grams", minimum=1, scale=2)
            add_btn = gr.Button("Add to today's log", variant="secondary")
        with gr.Column(scale=6):
            step("Today", "Totals against a general 2,000 kcal adult reference.")
            summary = gr.HTML(totals_html([]))
            items = gr.Dataframe(headers=["Dish", "Grams", "kcal", "Protein g", "Carbs g", "Fat g"],
                                 label="Food log", interactive=False, wrap=True)
            clear_btn = gr.Button("Clear today's log", size="sm", variant="stop")
            step("3. Ask about your day", "Ask about calories, macros, balance, or any of the 101 dishes.")
            chatbot = gr.Chatbot(label="Nutrition assistant", height=260, show_copy_button=False)
            with gr.Row():
                box = gr.Textbox(show_label=False, placeholder="Is my day balanced? How much protein is in ramen?",
                                 scale=5, container=False)
                send_btn = gr.Button("Send", variant="primary", scale=1, min_width=90)
            gr.Examples(["How many calories so far?", "Is my day balanced?", "How much protein is in ramen?"],
                        box, label="Try asking")
    gr.HTML('<p class="nut-hint">Nutrition values are rough averages per 100 g, not medical advice. '
            'Photos are used only for the prediction and are not stored.</p>')
    gr.HTML(FOOTER)

    analyse_btn.click(analyse, photo, [guesses, food, info])
    photo.upload(analyse, photo, [guesses, food, info])
    add_btn.click(add_food, [food, grams, log_state], [log_state, items, summary])
    clear_btn.click(clear, None, [log_state, items, summary])
    box.submit(chat, [box, chatbot, log_state], [box, chatbot])
    send_btn.click(chat, [box, chatbot, log_state], [box, chatbot])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)),
                show_api=False)
