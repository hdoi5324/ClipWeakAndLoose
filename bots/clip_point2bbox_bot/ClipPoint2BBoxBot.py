import os
import sys
import numpy as np

from PIL import Image
import cv2

from sqapi.annotate import Annotator
from sqapi.helpers import cli_init, create_parser
from sqapi.media import SQMediaObject

from clip_wl.clip_detection import ClipPointFactory
from bots.clip_point2bbox_bot.loose_squidle_data import LooseSquidleData

sys.path.append(os.path.join(os.getcwd(), './AnnotationMapping/source'))
from coco_mapping.generate_coco_annotations import generate_coco_annotations

from scipy.ndimage import label, find_objects

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
import logging
from detectron2.utils.logger import setup_logger


class ClipPoint2BBox(Annotator):
    def __init__(self, 
                 pos_class: int,
                 coco_mapping: str,
                 pos_prompts: list,
                 neg_prompts: list,
                 prob_thresh: float,
                 model_access_token,
                 n_from_page=None,
                 starting_page=None,
                 append_to_file=None,
                 coco_dir="./outputs",
                 cache_dir="./outputs/squidle_cache",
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
                                        neg_prompts, 
                                        model_access_token=model_access_token)

        self.threshold = prob_thresh
        self.n_from_page = n_from_page
        self.starting_page = 1 if starting_page is None else starting_page
        self.append_to_file = append_to_file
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
        # if self.non_supplementary: #todo: Removed as stopped creating squidle annotation set.
        #    annotation_set = original_annotation_set
        # else:
        #    annotation_set = self.create_supplemental_annotation_set(parent_data=original_annotation_set)
        annotation_set = original_annotation_set
        # CHANGE HERE
        self.coco_factory.setup_directories(f"loose_{annotation_set['id']}")
        self.hm_dir = os.path.join(self.coco_dir, f"loose_{annotation_set['id']}")

        counts = self.annotate_media_list(annotation_set, n_from_page=self.n_from_page, page=self.starting_page)

        ## END CHANGE

        return counts

    # todo: generate images without coco file. filter number of images processed
    # todo: store image somewhere sensible
    # todo: option on what to do with uncertain points - nothing, create bounding box or blank out.
    # todo: option on what image to save - None, hm, hm_bb
    def annotate_media_list(self, annotation_set_data, page=1, results_per_page=200, n_from_page=None):
        """
        Processes media items by creating a heatmap, identifying high and low confidence boxes
        around points and adds 'dummy' boxes for points in low confidence regions, then adding
        details to 'coco_factory' to generate coco annotation data.
        Uses recursive get of media objects.
        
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

        counts = dict(media=0, points=0, annotations=0, new_points=0, new_annotations=0)
        logger = logging.getLogger("sqbot")
        logger.info(f"Refresh squidle connection {self.sqapi.connect()}")
        logger.info(f"Processing page {page} of {media_list.get('total_pages')}")
        media_objects = media_list.get('objects')
        n = len(media_objects) if n_from_page is None else min(n_from_page, len(media_objects))
        for m in media_objects[:n]:
            counts["media"] += 1
            logger.info(f"\nProcessing: media item {counts['media'] + (page - 1) * n} / {num_results}")
            media_url = m.get('path_best')
            media_type = m.get("media_type", {}).get("name")
            mediaobj = SQMediaObject(media_url, media_type=media_type, media_id=m.get('id'))

            # get media annotations. If this frame has not been observed, it will generat the annotations through the request
            base_annotation_set_id = annotation_set_data.get("parent_id") or annotation_set_data.get("id")
            media_annotations = self.sqapi.get(
                f"/api/media/{m.get('id')}/annotations/{base_annotation_set_id}").execute().json()
            points = media_annotations.get('annotations')
            counts["points"] += len(points)

            if len(points) > 0:
                # Get heatmap
                img = self.get_img(mediaobj, cache_dir=self.cache_dir)             

                # Convert to LAB color space
                hsv = cv2.cvtColor(np.array(img), cv2.COLOR_BGR2HSV)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                hsv[..., 2] = clahe.apply(hsv[..., 2])
                img_clahe = Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

                if mediaobj.url not in self.heatmap_cache:
                    heatmap = self.clipper.generate_heatmap_from_anchors(img)
                    self.heatmap_cache[mediaobj.url] = heatmap
                else:
                    heatmap = self.heatmap_cache[mediaobj.url]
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
    
                high_with_point, high_no_point, low_confidence_points, low_with_point = self.clipper.get_boxes_from_heatmap(
                    heatmap, xy_points,
                    threshold=self.threshold,
                    dummy_size=32,
                    img=img,
                    image_dir=self.hm_dir,
                    suffix=f"{self.get_image_name(mediaobj.url)[:-4]}")
                unknown_boxes = high_no_point
                annotation_boxes = high_with_point + low_with_point
                loose_crop_annotations, loose_crops = self.clipper.get_annotations_and_crops_from(img, heatmap,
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
                                                                             threshold=self.threshold,
                                                                             suffix=f"{self.get_image_name(mediaobj.url)[:-4]}_{x_px}_{y_px}",
                                                                             img=img_array,
                                                                             )
            if bbox is not None:
                polygon = self.tensor2polygon(bbox)
                # plgn = [[p[1]*img.width + y_px, p[0]*img.height + x_px] for p in plgn]
                data = dict(pixels=dict(polygon=polygon, width=mediaobj.width, height=mediaobj.height))

                # if annotation_set_id is the same on the point then patch it otherwise add point with annotation
                base_annotation_set_id = self.sqapi.get(f"/api/point/{point_id}", json_data=data).execute().json()[
                    'annotation_set_id']
                if annotation_set_id == base_annotation_set_id:
                    if isinstance(polygon, list) and len(polygon) > 2:
                        try:
                            print("patch point")
                            # self.sqapi.patch(f"/api/point/{point_id}", json_data=data).execute()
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
                    # r = self.sqapi.post("/api/point", json_data=data).execute()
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
