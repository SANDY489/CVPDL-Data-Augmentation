import os
import shutil
from pytorch_fid import fid_score
from PIL import Image
import os

def resize_images(input_folder, output_folder, target_size=(512, 512)):
    """Resize all images in the input folder to the target size and save them to the output folder."""
    os.makedirs(output_folder, exist_ok=True)
    
    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        # Skip if the image already exists
        if os.path.exists(output_path):
            print(f"Skipped: {output_path} (already exists)")
            continue

        try:
            with Image.open(input_path) as img:
                img_resized = img.resize(target_size, Image.Resampling.LANCZOS)  # Resize image
                img_resized.save(output_path)
                print(f"Processed: {output_path}")
        except Exception as e:
            print(f"Could not process file {input_path}: {e}")

# Paths to input and output folders

# Paths to real and generated image directories
real_images_path = "/project/aimm/sandycch/cvpdl_hw3/images/"
generated_images1_path = "/project/aimm/sandycch/cvpdl_hw3/t2i_prompt1/"
generated_images2_path = "/project/aimm/sandycch/cvpdl_hw3/t2i_prompt2/"
generated_images3_path = "/project/aimm/sandycch/cvpdl_hw3/GLIGEN/generated_images"


resized_real_images_path = "/project/aimm/sandycch/cvpdl_hw3/resized_images/"

# Resize images to 512x512
# resize_images(real_images_path, resized_real_images_path, target_size=(512, 512))
# print("done subset!")


# Calculate FID using subsets
fid_value = fid_score.calculate_fid_given_paths(
    [resized_real_images_path, generated_images1_path],
    batch_size=50,
    device="cuda",
    dims=2048
)

print(f"FID: {fid_value}")

fid_value = fid_score.calculate_fid_given_paths(
    [resized_real_images_path, generated_images2_path],
    batch_size=50,
    device="cuda",
    dims=2048
)

print(f"FID: {fid_value}")

