import json
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import AutoProcessor, AutoModelForVisualQuestionAnswering
from torch.amp import autocast
import torch

# Load the processor and model
# processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
# model = Blip2ForConditionalGeneration.from_pretrained(
#     "Salesforce/blip2-opt-2.7b",
#     device_map="balanced_low_0",
#     torch_dtype=torch.float16
# )

processor = AutoProcessor.from_pretrained("Salesforce/blip2-opt-6.7b")
model = AutoModelForVisualQuestionAnswering.from_pretrained(
    "Salesforce/blip2-opt-6.7b",
    device_map="balanced_low_0",
    torch_dtype=torch.float16
)

model.gradient_checkpointing_enable()  # Enable gradient checkpointing for memory optimization

# Load the label file
with open("label.json", "r") as file:
    labels_data = json.load(file)

# Define batch size
batch_size = 10  # Adjust this value based on your GPU memory capacity

# Process dataset in batches
for i in range(0, len(labels_data), batch_size):
    batch = labels_data[i:i + batch_size]
    print(f"Processing batch {i // batch_size + 1} of {len(labels_data) // batch_size + 1}...")

    for entry in batch:
        try:
            image_path = f"images/{entry['image']}"  # Adjust path as needed
            image = Image.open(image_path).convert('RGB')

            # Generate caption
            with autocast("cuda"):
                inputs = processor(image, return_tensors="pt")
                inputs = {k: v.to("cuda") for k, v in inputs.items()}  # Move tensors to GPU
                outputs = model.generate(**inputs)

            generated_caption = processor.decode(outputs[0], skip_special_tokens=True)

            print(f"Generated Caption: {generated_caption}")

            # Construct prompts using labels
            labels = entry["labels"]
            prompt_w_label = f"{generated_caption}. This image contains: {', '.join(labels)}."
            prompt_w_suffix = f"{generated_caption}. Objects detected: {', '.join(labels)}."

            # Update entry
            entry["generated_text"] = generated_caption
            entry["prompt_w_label"] = prompt_w_label
            entry["prompt_w_suffix"] = prompt_w_suffix

        except RuntimeError as e:
            print(f"Error processing {entry['image']}: {e}")
        finally:
            # Free GPU memory
            del inputs
            torch.cuda.empty_cache()

    # Save intermediate results after each batch
    with open(f"json_blip6.7/updated_label_batch_{i // batch_size + 1}.json", "w") as file:
        json.dump(batch, file, indent=4)

# Save the final updated label file
with open("updated_label_67.json", "w") as file:
    json.dump(labels_data, file, indent=4)
