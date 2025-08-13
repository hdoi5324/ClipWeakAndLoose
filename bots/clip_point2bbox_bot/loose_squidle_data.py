import os
from collections import OrderedDict
import logging

import numpy as np
from PIL import Image

from AnnotationMapping.source.coco_mapping.datasets import SourceData
from AnnotationMapping.source.coco_mapping.squidle_data import SquidleData
from AnnotationMapping.source.coco_mapping.utils_squidle import get_image_name

logger = logging.getLogger("sqbot")



class LooseSquidleData(SquidleData):    
    def __init__(self, squidle_class_id, coco_mapping, output_dir, split='train'):
        super(SourceData, self).__init__()
        self.sq_id_to_cat_id = {cat: i + 1 for i, cat in enumerate([squidle_class_id])}
        self.coco_mapping_list = [coco_mapping]
        
        self.output_dir = output_dir
        self.media_dict = OrderedDict()
        self.split = split
        self.split_dict = {split: []} # List of keys which are the path to images

    
    def setup_directories(self, folder_name):
        coco_dir = os.path.join(self.output_dir, folder_name)
        os.makedirs(coco_dir, exist_ok=True)
        self.image_dir = os.path.join(coco_dir, "images")
        os.makedirs(self.image_dir, exist_ok=True)
        self.annotation_path = os.path.join(coco_dir, "annotations")
        os.makedirs(self.annotation_path, exist_ok=True)

            
            
    def add_weak_loose_training(self, mediaobj, point, ann_bbox, ann_polygon, loose_crop, other_boxes):
        # Get image, crop it and save it
        if loose_crop is not None:
            image_filename = get_image_name(mediaobj.url)
            cropped_filename = f"{image_filename[:-4]}_{point['id']}{image_filename[-4:]}"
            logger.debug(f"Mediaobj url: {mediaobj.url} cropping with loose crop {loose_crop}")
            img = mediaobj.data()
            img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
            cropped_pil = img.crop(loose_crop)
            cropped_path = os.path.join(self.image_dir, cropped_filename)
            cropped_pil.save(cropped_path)
            self.split_dict[self.split].append(cropped_path)
            
            # Create image and annotation data dictionaries and store under path
            img_data = {'file_name': cropped_filename,
                        'height': cropped_pil.height,
                        'width': cropped_pil.width,
                        'id': point['id'],}
            squidle_ann = point['annotations'][0]        
            ann_bbox = [ann_bbox[0]-loose_crop[0], ann_bbox[1]-loose_crop[1], ann_bbox[2]-ann_bbox[0], ann_bbox[3]-ann_bbox[1]] # xywh
            ann_polygon = [[p[0]-loose_crop[0], p[1]-loose_crop[1]] for p in ann_polygon]
            annotation = {'bbox': ann_bbox, # x0, y0, width, height
                          'category': self.sq_id_to_cat_id.get(squidle_ann['label_id'], 0), 
                          'polygon': ann_polygon, 
                          'source': 'clip_bot'}
            self.media_dict[cropped_path] = img_data, [annotation]


    def add_weak_loose_training_for_image_annotations(self, mediaobj, img, points, ann_bboxes, loose_crops, all_annotations, unknown_boxes=None):
        # Get image, save original, crop it and save it
        image_filename = get_image_name(mediaobj.url)
        orig_img_path = os.path.join(self.image_dir, image_filename)
        img.save(orig_img_path)        
        #img = mediaobj.data()
        #img = Image.fromarray(img) if isinstance(img, np.ndarray) else img 
        point = points[0]

        for n, (loose_crop, anns) in enumerate(zip(loose_crops, ann_bboxes)):
            cropped_filename = f"{image_filename[:-4]}_{n}{image_filename[-4:]}"
            logger.debug(f"Mediaobj url: {mediaobj.url} cropping with loose crop {loose_crop}")

            cropped_pil = img.crop(loose_crop)
            cropped_path = os.path.join(self.image_dir, cropped_filename)
            cropped_pil.save(cropped_path)
            self.split_dict[self.split].append(cropped_path)
            
            # Create image and annotation data dictionaries and store under path
            img_data = {'file_name': cropped_filename,
                        'height': cropped_pil.height,
                        'width': cropped_pil.width,
                        'id': f"{mediaobj.id}_{n}",
                        }
            squidle_anns = []
            for ann_bbox in anns:
                squidle_ann = point['annotations'][0]
                coco_bbox = [ann_bbox[0]-loose_crop[0], ann_bbox[1]-loose_crop[1], ann_bbox[2]-ann_bbox[0], ann_bbox[3]-ann_bbox[1]] # xywh
                #coco_polygon = 
                annotation = {'bbox': coco_bbox, # x0, y0, width, height
                              'category': self.sq_id_to_cat_id.get(squidle_ann['label_id'], 0), 
                              #'polygon': ann_polygon, 
                              'source': 'clip_bot'}
                squidle_anns.append(annotation)
            self.media_dict[cropped_path] = img_data, squidle_anns
            
        if unknown_boxes is not None:
            erased_filename = f"{image_filename[:-4]}_erased{image_filename[-4:]}"
            logger.info(f"Mediaobj url: {mediaobj.url} erasing boxes with unknown objects {unknown_boxes}")

            erased_pil = add_white_noise_to_boxes(img, unknown_boxes)
            erased_path = os.path.join(self.image_dir, erased_filename)
            erased_pil.save(erased_path)
            self.split_dict[self.split].append(erased_path)
            img_data = {'file_name': erased_filename,
                        'height': erased_pil.height,
                        'width': erased_pil.width,
                        'id': f"{mediaobj.id}_erased",
                        }
            squidle_anns = []
            for ann_bbox in all_annotations:
                squidle_ann = point['annotations'][0] # assumes only one class being processed.
                coco_bbox = [ann_bbox[0], ann_bbox[1], ann_bbox[2]-ann_bbox[0], ann_bbox[3]-ann_bbox[1]] # xywh
                annotation = {'bbox': coco_bbox, # x0, y0, width, height
                              'category': self.sq_id_to_cat_id.get(squidle_ann['label_id'], 0), 
                              #'polygon': ann_polygon, 
                              'source': 'clip_bot'}
                squidle_anns.append(annotation)
            self.media_dict[erased_path] = img_data, squidle_anns
                
    def get_image_data(self, split, i):
        img_path = self.split_dict[split][i]
        img_data, image_annotations = self.media_dict[img_path]
        return img_data, image_annotations, img_path


def add_white_noise_to_boxes(image, boxes):
    img_array = np.array(image)

    for x0, y0, x1, y1 in boxes:
        noise = np.random.randint(0, 256, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
        img_array[y0:y1, x0:x1] = noise

    return Image.fromarray(img_array)
