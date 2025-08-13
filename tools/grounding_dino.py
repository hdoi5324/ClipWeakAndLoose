"""
This script uses Grounding DINO to detect objects in an image based on a text prompt
and draws bounding boxes around them.

Installation Instructions:
Run the following commands in your terminal before executing this script:
------------------------------------------------------------
pip install git+https://github.com/IDEA-Research/GroundingDINO.git
pip install transformers opencv-python matplotlib
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1/groundingdino_swint_ogc.pth
------------------------------------------------------------
"""

import cv2
import matplotlib.pyplot as plt
from groundingdino.util.inference import load_model, predict, annotate

# Load the Grounding DINO model
model_config_path = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
model_checkpoint_path = "GroundingDINO/groundingdino_swint_ogc.pth"
model = load_model(model_config_path, model_checkpoint_path)

# Load and display the image
image_path = input("Enter the path to your image file: ")
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get the text prompt from the user
prompt = input("Enter your text prompt (e.g., 'a dog, a person, a bicycle'): ")

# Run object detection
boxes, logits, phrases = predict(
    model=model,
    image=image_rgb,
    caption=prompt,
    box_threshold=0.3,
    text_threshold=0.25
)

# Annotate and display the image
annotated_image = annotate(image_rgb, boxes, phrases)
plt.imshow(annotated_image)
plt.axis('off')
plt.title("Detected Objects")
plt.show()
