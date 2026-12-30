from fastcore.all import L
from fastbook import *

path_to_images = Path('images')

#files = get_image_files(path_to_images)

def grandparent_label(o):
    return Path(o).parent.parent.name


data_block = DataBlock(
    blocks=(ImageBlock,CategoryBlock),
    get_items=get_image_files,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    get_y=grandparent_label,
    item_tfms=[Resize(192, method='squish')]
).dataloaders(path_to_images)

learn = vision_learner(data_block, resnet34, metrics=error_rate)
learn.fine_tune(8)

item,_,probs = learn.predict(PILImage.create('images.jpeg'))

recycling = [
    "aluminum_food_cans",
    "aluminum_soda_cans",
    "cardboard_boxes",
    "cardboard_packaging",
    "glass_beverage_bottles",
    "glass_food_jars",
    "magazines",
    "newspaper",
    "office_paper",
    "plastic_detergent_bottles",
    "plastic_food_containers",
    "plastic_soda_bottles",
    "plastic_water_bottles",
    "steel_food_cans"
]

trash = [
    "aerosol_cans",
    "clothing",
    "coffee_grounds",
    "disposable_plastic_cutlery",
    "eggshells",
    "food_waste",
    "glass_cosmetic_containers",
    "paper_cups",
    "plastic_cup_lids",
    "plastic_shopping_bags",
    "plastic_straws",
    "plastic_trash_bags",
    "shoes",
    "styrofoam_cups",
    "styrofoam_food_containers",
    "tea_bags"
]


trash_or_recycling = "trash" if item in trash else "recycling"


print(f"This is a: {item}.")
print(f"\nThis item is {trash_or_recycling}")
print(f"Probability it's a {item}: {probs[0]:.4f}")



