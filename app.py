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


def log_tables(log):
    t = totals(log)
    items = [[pretty(i["food"]), i["grams"]] + [round(i[k], 1) for k in DAILY] for i in log]
    summary = [[NAMES[k], f"{t[k]:.0f}{UNITS[k]}", f"{t[k] / DAILY[k]:.0%}"] for k in DAILY]
    return items, summary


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


with gr.Blocks(title="NutriAI", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.Markdown("# 🥗 NutriAI: AI Nutrition Assistant\nUpload a meal photo, log your portion, then ask about your day.")
    log_state = gr.State([])
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="pil", label="Food photo", height=280)
            analyse_btn = gr.Button("Analyse photo", variant="primary")
            guesses = gr.Label(label="Best matches", num_top_classes=3)
            info = gr.Markdown()
            with gr.Row():
                food = gr.Dropdown(CHOICES, label="Food (correct it if needed)", value=None)
                grams = gr.Number(value=200, label="Portion (g)", minimum=1)
            add_btn = gr.Button("Add to today's log")
        with gr.Column():
            summary = gr.Dataframe(headers=["Nutrient", "Today", "% of daily reference"], label="Today's totals",
                                   value=log_tables([])[1], interactive=False)
            items = gr.Dataframe(headers=["Food", "Grams", "kcal", "Protein", "Carbs", "Fat"], label="Food log",
                                 interactive=False)
            clear_btn = gr.Button("Clear log", size="sm")
            chatbot = gr.Chatbot(label="Nutrition assistant", height=240)
            box = gr.Textbox(show_label=False, placeholder="Is my day balanced? How much protein is in ramen?")
            gr.Examples(["How many calories so far?", "Is my day balanced?", "How much protein is in ramen?"], box)
    gr.Markdown("Recognises the 101 dishes in the Food-101 dataset. Nutrition values are rough averages, not medical advice. "
                "Photos are not used for anything but the prediction.")

    analyse_btn.click(analyse, photo, [guesses, food, info])
    add_btn.click(add_food, [food, grams, log_state], [log_state, items, summary])
    clear_btn.click(clear, None, [log_state, items, summary])
    box.submit(chat, [box, chatbot, log_state], [box, chatbot])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)),
                show_api=False)
