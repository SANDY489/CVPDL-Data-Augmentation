"""
import json
from PIL import Image
from torch.amp import autocast
from diffusers import DiffusionPipeline, DDIMScheduler
import torch

pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16).to("cuda")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

with open("label.json", "r") as file:
    labels_data = json.load(file)
batch_size = 8

for i in range(0, len(labels_data), batch_size):
    batch = labels_data[i:i + batch_size]
    print(f"Processing batch {i // batch_size + 1} of {len(labels_data) // batch_size + 1}...")

    # Prepare the prompts for the current batch
    prompts = [entry["prompt_w_suffix"] for entry in batch]

    # Generate images in a batch
    with autocast("cuda"):
        results = pipe(prompts)

    # Save generated images
    for entry, result in zip(batch, results.images):
        output_filename = f"t2i_prompt2/{entry['image'].split('.')[0]}.png"  # Ensure PNG format
        result.save(output_filename)
        print(f"Saved {output_filename}")

print("Batch processing completed.")

"""

import json
from PIL import Image
from torch.amp import autocast
from diffusers import DiffusionPipeline, DDIMScheduler
import torch

# Load pipeline
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1", 
    torch_dtype=torch.float16
).to("cuda")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
# pipe.enable_xformers_memory_efficient_attention()
pipe.safety_checker = None  # Disable safety checker to save memory

# Load label data
with open("/project/aimm/sandycch/cvpdl_hw3/updated_label_67.json", "r") as file:
    labels_data = json.load(file)

# Batch size for generation
batch_size = 3  # Adjust to fit your GPU memory

# Process batches
for i in range(0, len(labels_data), batch_size):
    batch = labels_data[i:i + batch_size]
    print(f"Processing batch {i // batch_size + 1} of {len(labels_data) // batch_size + 1}...")

    # Prepare prompts for the current batch
    prompts = [entry["prompt_w_label"] for entry in batch]

    # Generate images in a batch
    with torch.no_grad():
        with autocast("cuda"):
            results = pipe(prompts)

    # Save generated images
    for entry, result in zip(batch, results.images):
        output_filename = f"t2i_prompt1/{entry['image'].split('.')[0]}.png"
        resized_image = result.resize((512, 512), Image.LANCZOS)
        resized_image.save(output_filename)
        print(f"Saved {output_filename}")

    # Clear CUDA cache
    torch.cuda.empty_cache()

print("Batch processing completed.")
