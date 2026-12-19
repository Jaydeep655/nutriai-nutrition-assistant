# NutriAI: AI Nutrition Assistant

Upload a food photo, log the portion, and ask about your day.

- **Recognition:** [nateraw/food](https://huggingface.co/nateraw/food), a Vision Transformer already fine-tuned on Food-101 (101 dishes), converted to int8 ONNX by `export_onnx.py`.
- **Tracker:** calories, protein, carbs and fat by portion, kept separately for each visitor.
- **Chatbot:** rule-based answers about intake, meal balance and the 101 dishes.

Nutrition values are rough averages, not medical advice.

## Run
```
pip install -r requirements.txt
python app.py
```
Or use the Dockerfile. `render.yaml` deploys it to Render's free plan.
