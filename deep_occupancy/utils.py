import torch
from torchvision.transforms import v2
from PIL import Image
import rasterio

default_image_transform = v2.Compose([
    v2.Resize(224),
    v2.CenterCrop(224),
    v2.PILToTensor(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

default_image_transform_train = v2.Compose([
    v2.Resize(224),
    v2.CenterCrop(224),
    # v2.RandAugment(),  # TODO: re-enable
    v2.PILToTensor(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_image(path, transform=default_image_transform):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if transform is not None:
            image = transform(image)
        return image


def load_sat(path, transform=default_image_transform):
    if path.endswith(".tif"):
        with rasterio.open(path) as src:
                
            # read B4 (R), B3 (G), B2 (B)
            image = src.read([src.descriptions.index(band) + 1 for band in ["B4", "B3", "B2"]])

            # TODO: transforms?

            return image

    else:
    
        with Image.open(path) as image:
            image = image.convert("RGB")
            if transform is not None:
                image = transform(image)
            return image
        

def batch_collate_ignore_none(batch):
    return torch.utils.data.default_collate([{k: v for k, v in b.items() if v is not None} for b in batch if b is not None])