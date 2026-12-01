# IndicSent M Demo Script

Use this script only after real checkpoints and saved examples exist. Replace each bracketed item with a test example selected from the generated prediction files.

## 0 to 12 seconds

On screen: Open the Streamlit app and show the title, the model selector, and the empty upload area.

Say: “IndicSent-M classifies the sentiment of Hinglish memes. We compare caption-only, image-only, and fused models.”

## 12 to 27 seconds

On screen: Upload [correct_example_image] and paste [correct_example_caption]. Select [best_model_checkpoint].

Say: “This is a test example that the selected model predicts correctly. The probability bars show the three sentiment scores.”

## 27 to 42 seconds

On screen: Point to the LIME word weights and Grad-CAM overlay for the same example.

Say: “The word explanation highlights caption tokens that affected this result. The blue overlay shows image regions that influenced the image branch.”

## 42 to 58 seconds

On screen: Upload [disagreement_example_image], paste [disagreement_example_caption], then switch between a text checkpoint and a fusion checkpoint.

Say: “Here the caption-only and fused models disagree. We report this subset separately because it tests whether the image changes the decision.”

## 58 to 75 seconds

On screen: Upload [failure_example_image] and paste [failure_example_caption]. Show the wrong prediction and explanation.

Say: “This is an honest failure. The meme uses [sarcasm or cultural context], which the frozen features do not capture well.”

## 75 to 90 seconds

On screen: Show the results summary and project status file.

Say: “The project is scoped to Hinglish. It reports macro-F1 across three seeds, and it treats sarcasm and dataset access as important limitations.”
