import os
import sys
import numpy as np
import json
import random

from PIL import Image
import cv2
    
import time
from urllib3.exceptions import MaxRetryError

from sqapi.annotate import Annotator
from sqapi.helpers import cli_init, create_parser
from sqapi.media import SQMediaObject

from clip_wl.clip_detection import ClipPointFactory
from bots.clip_point2bbox_bot.loose_squidle_data import LooseSquidleData

sys.path.append(os.path.join(os.getcwd(), './AnnotationMapping/source'))
from coco_mapping.generate_coco_annotations import generate_coco_annotations
from coco_mapping.squidle_connection import SquidleConnection

from scipy.ndimage import label, find_objects

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
import logging
from detectron2.utils.logger import setup_logger


def get_background_annotations(media_id, label_ids, sqapi, label_scheme_id=7):
    squidle_connection = SquidleConnection(api_key=sqapi.api_key, host=sqapi.host)
    filter_list = []
    filter_list.append(dict(name="label", op="has", val=dict(name="id", op="not_in", val=list(label_ids))))
    filter_list.append(dict(name="annotation_set", op="has", val=dict(name="is_real_science", op="eq", val=True)) ) 
    filter_list.append(dict(name="needs_review", op="eq", val=str(False)))
    filter_list.append(dict(name="point", op="has", val=dict(name="has_xy", op="eq", val=True)))
    filter_list.append(dict(name="point", op="has",val={"name":"media_id","op":"eq","val":media_id}))
    #filter_list.append(dict(name="label", op="has",val={"name":"label_scheme_id","op":"eq","val":label_scheme_id}))
    annotation_list = squidle_connection.recursive_get("/api/annotation", filter_list=filter_list)

    return annotation_list


class ClipPoint2BBox(Annotator):
    def __init__(self, 
                 pos_class: int,
                 coco_mapping: str,
                 pos_prompts: list,
                 neg_prompts: list,
                 prob_thresh: float,
                 use_sam=True,
                 use_mask=False,
                 use_background=0,
                 n_from_page=None,
                 starting_page=None,
                 coco_dir="./outputs",
                 cache_dir="./outputs/squidle_cache",
                 dummy_size=32,
                 anchor_sizes=[64, 128],
                 strides=[32, 64],
                 **annotator_args):
        """
        RandoBOT automated annotator
        An example of an automated labelling bot that selects random class labels to assign to points.
        It provides terrible suggestions, however it provides a simple boiler-plate example of how to integrate a
        Machine Learning algorithm for label suggestions.
        """
        super().__init__(**annotator_args)
        setup_logger(name="sqbot")
        self.clipper = ClipPointFactory(pos_class, 
                                        pos_prompts, 
                                        neg_prompts)

        self.threshold = prob_thresh
        self.n_from_page = n_from_page
        self.starting_page = 1 if starting_page is None else starting_page
        self.cache_dir = cache_dir
        self.coco_dir = coco_dir
        self.heatmap_cache = {}
        self.use_sam = True if use_sam is None else use_sam
        self.use_mask = False if use_mask is None else use_mask
        self.use_background = 0 if use_background is None else use_background
        self.dummy_size = dummy_size
        self.anchor_sizes = anchor_sizes
        self.strides = strides
        os.makedirs(self.cache_dir, exist_ok=True)

        self.cropped_data = []
        os.makedirs(self.coco_dir, exist_ok=True)
        self.no_clip = pos_prompts is None or len(pos_prompts) == 0
        if self.no_clip:
            split = "train_noclip"
        else:
            split = "train"
        if not self.use_sam:
            split += "_nosam"
        if self.use_background > 0:
            split += f"_bg{self.use_background}"
        self.coco_factory = LooseSquidleData(squidle_class_id=pos_class,
                                             coco_mapping=coco_mapping,
                                             output_dir=coco_dir,
                                             split=split)

    def process_annotation_set(self, original_annotation_set):
        """
        Process the annotation set by iterating through the media items in
        the media collection associated with the annotation set.
        :param original_annotation_set:
        :return: counts - dictionary
        """
        self.code2label = self.get_label_mappings(original_annotation_set)
        # if self.non_supplementary: ### Removed from original code as we don't need to save anything to squidle
        #    annotation_set = original_annotation_set
        # else:
        #    annotation_set = self.create_supplemental_annotation_set(parent_data=original_annotation_set)
        annotation_set = original_annotation_set
        # CHANGE HERE
        
        folder = "loose"
        if self.no_clip:
            folder += "_noclip"
        if not self.use_sam:
            folder += "_nosam"
        if self.use_background > 0:
            folder += f"_bg{self.use_background}"
        folder = f"{folder}_{annotation_set['id']}"
        as_string = "".join(map(str, self.anchor_sizes))
        ss_string = "".join(map(str, self.strides))
        folder = f"{folder}_a{as_string}_s{ss_string}_d{self.dummy_size}_p{self.threshold}"
        self.coco_factory.setup_directories(folder)
        self.hm_dir = os.path.join(os.path.join(self.coco_dir, folder), "artifacts")
        os.makedirs(self.hm_dir, exist_ok=True)

        counts = self.annotate_media_list(annotation_set, n_from_page=self.n_from_page, page=self.starting_page)
        self.split_annotation_files()
        logger = logging.getLogger("sqbot")
        logger.info(f"Processed {counts['media']} images with {counts['annotations']} annotations using {counts['points']} points and {counts['bg_points']} background points.")
        
        ## END CHANGE

        return counts

    def get_media_annotations_with_retry(self, media_id, base_annotation_set_id, retries=3, delay=5):
        for attempt in range(retries):
            try:
                media_annotations = self.sqapi.get(
                    f"/api/media/{media_id}/annotations/{base_annotation_set_id}").execute().json()
                return media_annotations
            except MaxRetryError as e:
                print(f"Attempt {attempt + 1} failed due to MaxRetryError: {e}")
                if attempt < retries - 1:
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    print("All retries failed.")
                    raise

    # todo: option on what to do with uncertain points - nothing, create bounding box or blank out.
    # todo: option on what image to save - None, hm, hm_bb
    def annotate_media_list(self, annotation_set_data, page=1, results_per_page=50, n_from_page=None):
        """
        Processes media items by creating a heatmap using CLIP, identifying high and low confidence boxes
        around points and adds 'dummy' boxes for points in low confidence regions, refine bbox with SAM,
        then adding details to 'coco_factory' to generate coco annotation data.
        Uses recursive get of media objects.
        Restarts possible using starting page in config
        
        :param annotation_set_data: details of annotation set
        :param page: page number being processed
        :param results_per_page: number of results to be retrieved per page
        :param n_from_page: if None process all media items else process n_from_page media objects.
        :return: counts of points, annotations, media items
        """
        media_collection_id = annotation_set_data.get("media_collection", {}).get("id")
        media_list = self.sqapi.get("/api/media", page=page, results_per_page=results_per_page).filter(
            name="media_collections", op="any", val=dict(name="id", op="eq", val=media_collection_id)
        ).order_by(field="timestamp_start", direction="asc").execute().json()
        num_results = media_list.get('num_results') if n_from_page is None else n_from_page * media_list.get('total_pages')

        counts = dict(media=0, points=0, annotations=0, new_points=0, new_annotations=0, bg_points=0)
        logger = logging.getLogger("sqbot")
        logger.info(f"Refresh squidle connection {self.sqapi.connect()}")
        logger.info(f"Processing page {page} of {media_list.get('total_pages')}")
        media_objects = media_list.get('objects')
        n = len(media_objects) if n_from_page is None else min(n_from_page, len(media_objects))
        for m in media_objects[:n]:
            counts["media"] += 1
            logger.info(f"\nProcessing: media item {counts['media'] + (page - 1) * results_per_page} / {num_results}")
            media_url = m.get('path_best')
            media_type = m.get("media_type", {}).get("name")
            mediaobj = SQMediaObject(media_url, media_type=media_type, media_id=m.get('id'))

            base_annotation_set_id = annotation_set_data.get("parent_id") or annotation_set_data.get("id")
            #media_annotations = self.sqapi.get(
            #    f"/api/media/{m.get('id')}/annotations/{base_annotation_set_id}").execute().json()
            media_annotations = self.get_media_annotations_with_retry(m.get('id'), base_annotation_set_id)
            points = media_annotations.get('annotations')
            counts["points"] += len(points)

            if len(points) > 0:
                # Get heatmap
                img = self.get_img(mediaobj, cache_dir=self.cache_dir)             

                #if mediaobj.url not in self.heatmap_cache:
                heatmap = self.clipper.generate_heatmap_from_anchors(img,
                    sizes=self.anchor_sizes, strides=self.strides, # urchins, red cup
                    #sizes=[128], strides=[64], # ob
                    image_dir=self.hm_dir,
                    save_patches=False,                                    
                    #suffix=f"{self.get_image_name(mediaobj.url)[:-4]}"
                                                                     )
                img_w, img_h = heatmap.shape[:2]
    
                # todo: if hm option save image and hm. if no coco file=> break
    
                # Filter points
                points_to_process = []
                for point in points:
                    class_id = point['annotations'][0]['label_id']
                    x = point.get('x')
                    y = point.get('y')
                    if class_id == self.clipper.pos_class and x is not None and y is not None:
                        points_to_process.append(point)
                xy_points = [(int(point.get('x') * img_w), int(point.get('y') * img_h)) for point in points_to_process]
                
                # Get background points
                if self.use_background > 0:
                    n_background = self.use_background
                    label_ids = [self.clipper.pos_class] # not great way to get this
                    background_ann = get_background_annotations(m['id'], label_ids, self.sqapi)
                    len_bg_ann = len(background_ann)
                    background_ann = random.sample(background_ann, n_background) if len_bg_ann > n_background else background_ann
                    background_xy_points = [(int(point['point'].get('x') * img_w), int(point['point'].get('y') * img_h)) for point in background_ann]
                    counts['bg_points'] += len(background_xy_points)
                    logger.info(f"Using background points {background_xy_points} from {len_bg_ann} points available.")
                else:
                    background_xy_points = []
                
                high_with_point, high_no_point, low_confidence_points, low_with_point = self.clipper.get_boxes_from_heatmap(
                    heatmap, xy_points,
                    threshold=self.threshold,
                    background_points=background_xy_points,
                    dummy_size=self.dummy_size,
                    use_sam=self.use_sam,
                    use_mask=self.use_mask,
                    img=img,
                    image_dir=self.hm_dir,
                    suffix=f"{self.get_image_name(mediaobj.url)[:-4]}")
                unknown_boxes = high_no_point
                annotation_boxes = high_with_point + low_with_point
                loose_crop_annotations, loose_crops = self.clipper.get_annotations_and_crops_from(heatmap,
                                                                                                  annotation_boxes,
                                                                                                  unknown_boxes)
                self.coco_factory.add_weak_loose_training_for_image_annotations(mediaobj, img, points,
                                                                                loose_crop_annotations, loose_crops,
                                                                                annotation_boxes, unknown_boxes)
                counts['annotations'] += len(loose_crop_annotations) + len(annotation_boxes)

        # continue until all images are processed
        generate_coco_annotations(self.coco_factory, self.coco_factory.annotation_path,
                                  self.coco_factory.coco_mapping_list)
        self.coco_factory.split_dict[self.coco_factory.split] = []
        if media_list.get("page") < media_list.get("total_pages"):
            _counts = self.annotate_media_list(annotation_set_data, 
                                               page=page + 1, 
                                               results_per_page=results_per_page,
                                               n_from_page=n_from_page)
            for k in counts.keys():
                counts[k] += _counts[k]

        return counts
    
    def split_annotation_files(self):
        """Splits the generated annotation files into cropped images, og images and erased images.
        """
        filename = f"{self.coco_factory.annotation_path}/instances_{self.coco_factory.split}.json"
        if os.path.exists(filename):
            with open(filename) as f:
                jdata = json.load(f)
                
            erased_images, cropped_images = [], []
            erased_annotations, cropped_annotations = [], []
            for i in jdata['images']:
                if '_erased' in i['file_name']:
                    erased_images.append(i)
                else:
                    cropped_images.append(i)
            
            erased_image_ids = set([i['id'] for i in erased_images])
            for a in jdata['annotations']:
                if a['image_id'] in erased_image_ids:
                    erased_annotations.append(a)
                else:
                    cropped_annotations.append(a)
            jdata['images'] = erased_images
            jdata['annotations'] = erased_annotations
            new_filename = f"{filename[:-5]}_erased_only.json"
            with open(new_filename, "w") as fp:
                json.dump(jdata, fp)
            print(f"{new_filename} saved!")
            
            jdata['images'] = cropped_images
            jdata['annotations'] = cropped_annotations
            new_filename = f"{filename[:-5]}_cropped_only.json"
            with open(new_filename, "w") as fp:
                json.dump(jdata, fp)
            print(f"{new_filename} saved!")
                
            for i in erased_images:
                i['file_name'] = i['file_name'].replace("_erased", "")
            jdata['images'] = erased_images
            jdata['annotations'] = erased_annotations
            new_filename = f"{filename[:-5]}_og_only.json"
            with open(new_filename, "w") as fp:
                json.dump(jdata, fp) 
            print(f"{new_filename} saved!")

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
