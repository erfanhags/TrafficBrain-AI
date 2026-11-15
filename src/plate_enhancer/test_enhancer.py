import cv2

from plate_enhancer import PlateEnhancer
from plate_enhancer.image_viewer import show_results


image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image could not be loaded.")

enhancer = PlateEnhancer()

results = enhancer.process(
    image,
    track_id="test_vehicle"
)

show_results(results)