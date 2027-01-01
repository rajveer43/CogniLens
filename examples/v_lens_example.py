"""Read what a vision encoder holds, layer by layer, with V-Lens (Huang and Wang, 2026).

    pip install "cognilens[vision]"
    python examples/v_lens_example.py [photo.jpg]

Downloads SmolVLM-256M-Instruct (about 500 MB) and takes a few minutes on a laptop. This shows how to call
the lens, not how well it can read: expect wrong colours and noisy top words. The model is very small (asked
directly, it does not name these colours either) and four drawn shapes are far too few to average over. The
paper uses A-OKVQA photographs, ordinary photographs for centring and Qwen3-VL-8B.
"""

import sys

from PIL import Image, ImageDraw

from cognilens import CogniVisionModel
from cognilens.lenses import VLens, VLensConfig

COLOURS = ("red", "blue", "green", "yellow")


def shape(colour: str, kind: str) -> Image.Image:
    image = Image.new("RGB", (384, 384), "white")
    getattr(ImageDraw.Draw(image), kind)([76, 76, 308, 308], fill=colour)
    return image


def main() -> None:
    model = CogniVisionModel.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct", torch_dtype="float32")
    # One 512-pixel view of each image instead of a grid of tiles, to keep memory low.
    model.processor.image_processor.do_image_splitting = False
    model.processor.image_processor.size = {"longest_edge": 512}

    lens = VLens(model, VLensConfig(k=5, layer_range=(8, 11), rows_per_pass=4))
    lens.fit([{"image": shape(colour, kind), "question": "What colour is the shape in this picture?",
               "answer": f"The shape is {colour}."}
              for colour, kind in zip(COLOURS, ("ellipse", "rectangle") * 2, strict=True)], progress=True)
    lens.fit_reference([{"image": shape(colour, kind)}
                        for colour in (*COLOURS, "orange", "purple", "gray", "black")
                        for kind in ("ellipse", "rectangle")])

    # Your photo, or one shape per colour that was not used for fitting.
    images = ({sys.argv[1]: Image.open(sys.argv[1]).convert("RGB")} if len(sys.argv) > 1 else
              {f"{colour} rounded square": shape(colour, "rounded_rectangle") for colour in COLOURS})
    candidates = [model.tokenizer.encode(" " + colour, add_special_tokens=False)[0] for colour in COLOURS]

    print(f"Best of {', '.join(COLOURS)} at vision layers {lens.fitted_layers}, read from the mean patch state:")
    for name, image in images.items():
        states = model.capture_vision({"image": image}, lens.fitted_layers)  # {layer: [row, patch, width]}
        # The mean over patches stands for the whole image; pass states[layer] to read every patch.
        means = {layer: states[layer].mean(1, keepdim=True) for layer in lens.fitted_layers}
        best = [COLOURS[int(lens.logits(mean, layer)[0, 0, candidates].argmax())] for layer, mean in means.items()]
        last = lens.fitted_layers[-1]
        print(f"  {name}: {best}")
        print(f"    top words of the whole vocabulary at layer {last}: {lens.read(means[last], last).labels[0][0]}")


if __name__ == "__main__":
    main()
