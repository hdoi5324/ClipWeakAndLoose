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

from clip_wl.clip_detection import ClipPointFactory
from bots.clip_point2bbox_bot.loose_squidle_data import LooseSquidleData
from AnnotationMapping.source.coco_mapping.generate_coco_annotations import generate_coco_annotations

from scipy.ndimage import label, find_objects

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
import logging
from detectron2.utils.logger import setup_logger

class ClipPoint2BBox(Annotator):
    def __init__(self, pos_class: int, coco_mapping: str, pos_prompts: list, neg_prompts: list, model_access_token, coco_dir="./outputs", cache_dir="./outputs/squidle_cache", **annotator_args):
        """
        RandoBOT automated annotator
        An example of an automated labelling bot that selects random class labels to assign to points.
        It provides terrible suggestions, however it provides a simple boiler-plate example of how to integrate a
        Machine Learning algorithm for label suggestions.
        """
        super().__init__(**annotator_args)
        setup_logger(name="sqbot")
        self.clipper = ClipPointFactory(pos_class, pos_prompts, neg_prompts, model_access_token=model_access_token)

        self.cache_dir = cache_dir
        self.coco_dir = coco_dir
        self.heatmap_cache = {}
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.cropped_data = []
        os.makedirs(self.coco_dir, exist_ok=True)
        self.coco_factory = LooseSquidleData(squidle_class_id=pos_class, 
                                             coco_mapping=coco_mapping,
                                             output_dir=coco_dir)


    def process_annotation_set(self, original_annotation_set):
        """

        :param original_annotation_set:
        :return:
        """
        self.code2label = self.get_label_mappings(original_annotation_set)
        #if self.non_supplementary: #todo: change back
        #    annotation_set = original_annotation_set
        #else:
        #    annotation_set = self.create_supplemental_annotation_set(parent_data=original_annotation_set)
            
        # CHANGE HERE
        #self.coco_factory.setup_directories(f"loose_{annotation_set['id']}")  #todo: change back
        self.coco_factory.setup_directories(f"loose_test")

        # END CHANGE
        
        #counts = self.annotate_media_list(annotation_set) #todo: change back
        counts = self.annotate_media_list(original_annotation_set)

        ## CHANGE HERE
        generate_coco_annotations(self.coco_factory, self.coco_factory.annotation_path, self.coco_factory.coco_mapping_list)  
        ## END CHANGE
        
        return counts
    
  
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

    def process_point(self, point, mediaobj, annotation_set_id, heatmap_patch=1):
        # Let's create a heatmap if necssary and a crop with bbox annotation
        img = self.get_img(mediaobj, cache_dir=self.cache_dir)
        if mediaobj.url not in self.heatmap_cache:
            heatmap = self.clipper.generate_heatmap_from_anchors(img,
                                                                 suffix=f"{self.get_image_name(mediaobj.url)[:-4]}")
            self.heatmap_cache[mediaobj.url] = heatmap
        else:
            heatmap = self.heatmap_cache[mediaobj.url]


        logger = logging.getLogger("sqbot")
        point_id = point.get("id")
        plgn = point.get("data", {})
        if plgn is not None:
            plgn = plgn.get("polygon")
        is_bbox = self.is_bbox(plgn)

        # if already a polygon, but not a bounding box, leave it out
        if not is_bbox and (isinstance(plgn, list) and len(plgn) >= 3):
            return
        
        img_array = np.array(img)

        x = point.get('x')
        y = point.get('y')
        t = point.get('t')
        class_id = point['annotations'][0]['label_id']
        if class_id == self.clipper.pos_class and x is not None and y is not None:
            x_px, y_px = int(x * img.width), int(y * img.height)
            do_simple = False
            if do_simple:
                bbox, likelihood = self.clipper.clip_bbox_from_point_simple(img_array,
                                                        x=x_px,
                                                        y=y_px,
                                                        t=t,
                                                        suffix=f"{self.get_image_name(mediaobj.url)}_{x_px}_{y_px}")
            else:
                bbox, likelihood = self.clipper.find_local_bbox_from_heatmap(heatmap,
                                                                                   x_px, 
                                                                                   y_px, 
                                                                                   threshold=0.6,
                                                                                   suffix=f"{self.get_image_name(mediaobj.url)[:-4]}_{x_px}_{y_px}",
                                                                                   img=img_array,
                                                                                   )
            if bbox is not None:
                polygon = self.tensor2polygon(bbox)
                #plgn = [[p[1]*img.width + y_px, p[0]*img.height + x_px] for p in plgn]
                data = dict(pixels=dict(polygon=polygon, width=mediaobj.width, height=mediaobj.height))
                
                # if annotation_set_id is the same on the point then patch it otherwise add point with annotation
                base_annotation_set_id = self.sqapi.get(f"/api/point/{point_id}", json_data=data).execute().json()['annotation_set_id']
                if annotation_set_id == base_annotation_set_id:
                    if isinstance(polygon, list) and len(polygon) > 2:
                        try:
                            print("patch point")
                            #self.sqapi.patch(f"/api/point/{point_id}", json_data=data).execute()
                        except Exception as e:
                            logger.info(f"Error: {e}")
                            pass
                else:
                    # Add a new point to supplementary set
                    data = self.create_annotation_label_point_px(
                        str(class_id), float(likelihood), col=x_px, row=y_px, polygon=polygon, width=mediaobj.width,
                        height=mediaobj.height)
                    data['annotation_set_id'] = base_annotation_set_id
                    data['media_id'] = mediaobj.id
                    if isinstance(data.get('annotation_label'), dict):
                        data['annotation_label']['annotation_set_id'] = annotation_set_id
                    print(f"data: {data}")
                    #r = self.sqapi.post("/api/point", json_data=data).execute()
                    print("post point")

                loose_crop, other_boxes = self.clipper.large_crop_around_point(heatmap, x_px, y_px, 
                        heatmap_patch_size=heatmap_patch,
                        threshold=0.6
                        )
                if loose_crop is not None:
                    self.coco_factory.add_weak_loose_training(mediaobj, point, bbox, polygon, loose_crop, other_boxes)
                else:
                    logger.info(f"ClipPoint2BBox.process_point: No suitable crop found around point {point_id}")
            else:
                logger.info(f"ClipPoint2BBox.process_point: No bounding box found for point {point_id}")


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

