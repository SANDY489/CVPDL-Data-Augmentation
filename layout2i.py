# from diffusers import DiffusionPipeline

# Load the pipeline
# pipe = DiffusionPipeline.from_pretrained("gligen/diffusers-generation-text-box").to("cuda")

# # Define the prompt
# prompt = "A high tech solarpunk utopia in the Amazon rainforest"

# # Generate the image
# image = pipe(prompt).images[0]

# # Save the generated image
# output_path = "solarpunk_utopia.png"
# image.save(output_path)

# print(f"Image saved as {output_path}")

# Load the GLIGEN pipeline
import json
from diffusers import DiffusionPipeline
import torch
from PIL import Image
import os

# Load the GLIGEN pipeline
pipe = DiffusionPipeline.from_pretrained(
    "gligen/diffusers-generation-text-box",
    torch_dtype=torch.float16
).to("cuda")
pipe.safety_checker = None  # Disable safety checker for memory optimization

# Load label data
with open("/project/aimm/sandycch/cvpdl_hw3/updated_label_67.json", "r") as file:
    labels_data = json.load(file)

def normalize_bboxes(bboxes, img_width, img_height):
    """Normalize bounding boxes to [0, 1] range."""
    normalized_bboxes = []
    for bbox in bboxes:
        x_min = bbox[0] / img_width
        y_min = bbox[1] / img_height
        x_max = bbox[2] / img_width
        y_max = bbox[3] / img_height
        normalized_bboxes.append([x_min, y_min, x_max, y_max])
    return normalized_bboxes

# Ensure output folder exists
output_folder = "generated_images"
os.makedirs(output_folder, exist_ok=True)

# Batch size
batch_size = 5  # Lower batch size to save memory

# Process data in batches
for i in range(0, len(labels_data), batch_size):
    pipe.to("cuda")  # Move pipeline to GPU
    batch = labels_data[i:i + batch_size]
    print(f"Processing batch {i // batch_size + 1} of {len(labels_data) // batch_size + 1}...")

    # Process each entry in the batch
    for entry in batch:
        # Extract data for the current entry
        prompt = entry["prompt_w_label"]
        bbox_coordinates = normalize_bboxes(entry["bboxes"], entry["width"], entry["height"])
        bbox_phrases = entry["labels"]

        # Convert bounding boxes to tensors
        bounding_boxes = torch.tensor(bbox_coordinates, dtype=torch.float16).unsqueeze(0).to("cuda")

        # Generate the image
        with torch.no_grad():
            output = pipe(prompt=prompt, grounding_boxes=bounding_boxes, phrases=bbox_phrases)
            torch.cuda.empty_cache()  # Clear GPU cache after generating each image

        # Resize the generated image to 512x512
        resized_image = output.images[0].resize((512, 512), Image.LANCZOS)

        # Save the resized image
        output_filename = f"{output_folder}/{entry['image'].split('.')[0]}.png"
        resized_image.save(output_filename)
        print(f"Saved {output_filename}")

    pipe.to("cpu")  # Move pipeline back to CPU to free GPU memory
    torch.cuda.empty_cache()  # Clear GPU cache after processing a batch
