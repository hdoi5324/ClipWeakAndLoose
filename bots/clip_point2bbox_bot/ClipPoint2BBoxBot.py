import random
import os
import numpy as np

from PIL import Image
import cv2

from sqapi.annotate import Annotator
from sqapi.request import query_filter as qf
from sqapi.helpers import cli_init, create_parser
from sqapi.media import SQMediaObject

import torch

from clip_wl.clip_detection import clip_bbox_from_point, get_clip_model

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


class ClipPoint2BBox(Annotator):
    def __init__(self, pos_class: int, pos_prompts: list, neg_prompts: list, model_access_token, cache_dir="./outputs/squidle_cache", **annotator_args):
        """
        RandoBOT automated annotator
        An example of an automated labelling bot that selects random class labels to assign to points.
        It provides terrible suggestions, however it provides a simple boiler-plate example of how to integrate a
        Machine Learning algorithm for label suggestions.
        """
        super().__init__(**annotator_args)
        self.pos_prompts = pos_prompts
        self.neg_prompts = neg_prompts
        self.pos_class = pos_class
        self.model_access_token = model_access_token

        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        # Load Clip model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # CLIPModel
        self.model, self.processor, self.device = get_clip_model(model_id=CLIP_MODEL_ID, access_token=model_access_token)

    def get_image_name(self, url):
        img_name = os.path.split(url)
        if len(img_name[1]) == 0:
            img_name = os.path.basename(img_name[0])
        else:
            img_name = img_name[1]
        return img_name

    def is_bbox(self, coordinates):
        if not isinstance(coordinates, list):
            return False
        if len(coordinates) not in [4, 5] or not all((isinstance(i, float) for i in p) for p in coordinates):
            return False  # The LineString must be closed with 4 corners

        # Check
        ind = 0 if coordinates[0][0] == coordinates[1][0] else 1
        matches = []
        for i in range(0, 4):
            matches.append(coordinates[i][ind] == coordinates[(i + 1) % 4][ind])
            ind = 0 if ind == 1 else 1

        return all(matches)

    def tensor2polygon(self, box):
        # Convert prediction boxes to pixel coordinates
        xmin = int(box[0])
        ymin = int(box[1])
        xmax = int(box[2])
        ymax = int(box[3])

        return [[xmin, ymin], [xmin, ymax], [xmax, ymax], [xmax, ymin], [xmin, ymin]]

    def process_point(self, point, mediaobj, annotation_set_id):
        point_id = point.get("id")
        plgn = point.get("data", {}).get("polygon")
        t = point.get('t')
        is_bbox = self.is_bbox(plgn)

        # if already a polygon, but not a bounding box, leave it out
        if not is_bbox and (isinstance(plgn, list) and len(plgn) >= 3):
            return

        new_points = []
        x = point.get('x')
        y = point.get('y')
        t = point.get('t')
        if point['annotations'][0]['label_id'] == self.pos_class and x is not None and y is not None:
            # Get bounding box
            img = self.get_img(mediaobj, cache_dir=self.cache_dir)

            # Get pixel location

            img_array = np.array(img)
            x_px, y_px = int(x * img.width), int(y * img.height)
            bbox, likelihood = clip_bbox_from_point(img_array,
                                                    x=x_px,
                                                    y=y_px,
                                                    model=self.model,
                                                    processor=self.processor,
                                                    pos_prompts=self.pos_prompts,
                                                    neg_prompts=self.neg_prompts,
                                                    name=f"{self.get_image_name(mediaobj.url)}_{x_px}_{y_px}")

            polygon = self.tensor2polygon(bbox)
            plgn = [[p[1]*img.width + y_px, p[0]*img.height + x_px] for p in plgn]
            data = dict(pixels=dict(polygon=polygon, width=mediaobj.width, height=mediaobj.height))
            if isinstance(polygon, list) and len(polygon) > 2:
                try:
                    self.sqapi.patch(f"/api/point/{point_id}", json_data=data).execute()
                except Exception as e:
                    print(f"Error: {e}")
                    pass

            ## todo: this isn't quite right?
            #p = self.create_annotation_label_point_px(
            #    str(self.pos_class),
            #    row=y,
            #    col=x,
            #    t=t,
            #    likelihood=likelihood,
            #    polygon=polygon,
            #    width=mediaobj.width,
            #    height=mediaobj.height,
            #    comment=""
            #)
            #new_points.append(p)

    def get_img(self, mediaobj, cache_dir=None):
        img = None
        save_img = False
        image_filepath = None
        if cache_dir is not None:
            # todo: get image cache working.  Need to save loaded image
            # Check cache first.
            image_name = self.get_image_name(mediaobj.url)
            image_filepath = os.path.join(cache_dir, image_name)
            if os.path.exists(image_filepath):
                img = Image.open(image_filepath).convert(
                    "RGB")  # has already been padded, so will return padded image
                mediaobj.height = img.height
                mediaobj.width = img.width
            else:
                save_img = True

        if img is None:
            if not mediaobj.is_processed:
                orig_image = mediaobj.data()
                img = mediaobj.data(
                    Image.fromarray(cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB)))  # convert to PIL Image
            else:
                img = mediaobj.data()  # will return processed image
        if save_img:
            img.save(image_filepath)
        return img


if __name__ == '__main__':
    # Running `bot = cli_init(RandoBOT)` would normally do all the steps below and initialise the class,
    # but in this instance we cant to add some extra commandline arguments to decide what annotation_sets to process

    # Get the cli arguments from the Class __init__ function signatures
    parser = create_parser(ClipPoint2BBox)

    # Add some additional custom cli args not related to the model
    parser.add_argument('--annotation_set_id', help="Process specific annotation_set", type=int)

    args = parser.parse_args()
    bot = ClipPoint2BBox(**vars(args))

    # Initialise annotation_set request using sqapi instance in Annotator class
    r = bot.sqapi.get("/api/annotation_set").filter("id", "eq", args.annotation_set_id)

    bot.start(r)

