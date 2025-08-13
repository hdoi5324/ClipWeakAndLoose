import sys
import os
from glob import glob
import logging
import clip
import torch
from PIL import Image
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

from torchvision import transforms
import numpy as np
from tqdm.auto import tqdm
import matplotlib.patches as patches
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from scipy.ndimage import label, find_objects
from skimage import measure


from detectron2.modeling.anchor_generator import DefaultAnchorGenerator
from transformers import CLIPProcessor, CLIPModel, CLIPVisionModel, CLIPConfig


# Add the path to the sam2 package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'sam2')))

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import clip
#import open_clip
import torch
import requests

ACCESS_TOKEN = ""
MODEL_ID = "openai/clip-vit-base-patch32"










class ClipPointFactory():
    def __init__(self, pos_class: int, pos_prompts: list, neg_prompts: list, model_id=MODEL_ID):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sam2_predictor = self.get_sam2_predictor(self.device)
        model_access_token = os.getenv('HF_TOKEN')
        if model_access_token:
            print("Hugging Face token retrieved successfully.")
        else:
            print("Hugging Face token not found. Make sure the environment variable is set.")

        self.model, self.processor = self.get_clip_model(model_access_token, model_id, device=self.device)
    
        self.pos_class = pos_class
        self.neg_prompts = neg_prompts
        self.pos_prompts = pos_prompts

        
    def get_clip_model(self, access_token, model_id=MODEL_ID, device="cuda"):
        model = CLIPModel.from_pretrained(model_id, token=access_token)
        processor = CLIPProcessor.from_pretrained(model_id, token=access_token)
        model.to(device)
        return model, processor
    
    def get_sam2_predictor(self, device="cuda"):
        sam2_checkpoint = "./models/sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)
        return SAM2ImagePredictor(sam2_model)

    def clip_bbox_from_point_simple(self, img_array, x, y, stride=16, patch_range=[24, 256, 48], suffix="", image_dir="./outputs"):
    
        # generate patches to iterate through
        scores = []
        classes = self.pos_prompts + self.neg_prompts
        #img_array = np.array(image)
        trial_patch_coords = get_surrounding_patch_coords(img_array, x, y, stride=stride, patch_range=patch_range)
        for coords in tqdm(trial_patch_coords):
            img = get_patch_img(img_array, coords[0], coords[1], coords[2], coords[3])
            #img = Image.open(p).convert("RGB")
            # img = transform(img)
            inputs = processor(
                images=img,  # image trasmitted to the model
                return_tensors="pt",  # return pytorch tensor
                text=classes,  # text trasmitted to the model
                padding=True
            ).to(model.device)  # move to device if possible
    
            score = model(**inputs).logits_per_image  # .item()
    
            # score = torch.mean(score[:,:len(prompts)]).item()  # apply softmax to get probabilities
            prob = torch.tensor(
                [torch.mean(score[:, :len(self.pos_prompts)], dim=1), torch.mean(score[:, len(self.pos_prompts):], dim=1)]).unsqueeze(
                dim=0).softmax(dim=1)
            score = prob[0][0].item()
            # sum up similarity scores
            scores.append(score)
    
        scores = np.array(scores)
        idx_max = np.argmax(scores)
    
    
        if len(suffix) > 0: # use suffix to indicate whether to save this image
            k = 3
            p_sz = 3
            top_k_indices = np.argsort(scores)[-k:][::-1]
            bottom_k_indices = np.argsort(scores)[:k][::-1]
            images = []
            headings = []
            img_array[y - p_sz:y + p_sz, x - p_sz:x + p_sz, :] = [0, 255, 0]
            for idx in np.hstack([top_k_indices, bottom_k_indices]):
                patch_img = get_patch_img(img_array, trial_patch_coords[idx][0], trial_patch_coords[idx][1], trial_patch_coords[idx][2], trial_patch_coords[idx][3])
                images.append(patch_img) #.convert("RGB"))
                headings.append(f"{scores[idx]:.2f}")
            joined_image = join_images_horizontally_with_headings(images, headings)
            joined_image.save(os.path.join(image_dir, f"point2box_{suffix}.jpg"))
        return trial_patch_coords[idx_max], scores[idx_max]

    ### Using this method
    def get_boxes_from_heatmap(self, heatmap, points, threshold, dummy_size=16, img=None, suffix="", image_dir="./outputs"):
        logger = logging.getLogger(name="sqbot")
        self.sam2_predictor.set_image(np.array(img))
        bboxes = self.get_bboxes_from_heatmap(heatmap, threshold=threshold)
        img_w, img_h = heatmap.shape[:2]
        point_box_indexes = [None] * len(points)
        low_confidence_points = []
    
        # Find index for the box that contains each point
        for j, box in enumerate(bboxes):
            for i, p in enumerate(points):
                if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]:
                    point_box_indexes[i] = j
        logger.info(f"point_box_indexes {point_box_indexes}, bboxes {bboxes}, points {points}")
        # for points that are not in a box create dummy box
        low_confidence_with_point, high_confidence_with_point = [], []
        for k, idx in enumerate(point_box_indexes):
            if idx is None:
                low_confidence_points.append(points[k])
                px, py = points[k]
                dummy_box = [px-dummy_size, py-dummy_size, px+dummy_size, py+dummy_size]
                dummy_box = [max(0, dummy_box[0]), max(0, dummy_box[1]), min(img_w, dummy_box[2]), min(img_h, dummy_box[3])]
                input_box = dummy_box
            else:
                input_box = bboxes[point_box_indexes[k]]
            input_points = [points[k]]
            input_label = np.array([1])
            masks, scores, logits = self.sam2_predictor.predict(
                point_coords=input_points,
                point_labels=input_label,
                box=input_box,
                multimask_output=True,
            )
            top_bbox = input_box
            top_score = 0.0
            found_new_box = False
            for m_idx in range(len(masks)): 
                mask = masks[m_idx]
                mask_polygon = mask_to_polygon(mask)
                if len(mask_polygon) > 0:
                    new_box = polygon_to_bbox(mask_polygon[0])
                    if is_point_inside_box(points[k], new_box):
                        top_bbox = new_box
                        found_new_box = True
                        top_score = scores[m_idx]
                        break
            if idx is None:
                low_confidence_with_point.append(top_bbox)
            else:
                high_confidence_with_point.append(top_bbox)
            logger.info(f"found_new_box {found_new_box} mask_index {m_idx if found_new_box else 'n/a'} top_score {top_score:.2f}, old_box {input_box}, new_box {top_bbox}")

        no_point_in_box_indexes = list(set([k for k in range(len(bboxes))]) - set([k for k in point_box_indexes if k is not None]))
        high_confidence_no_point = [bboxes[k] for k in no_point_in_box_indexes]
        #high_confidence_with_point = [bboxes[k] for k in list(set(point_box_indexes)) if k is not None]
        logger.info(f"high_confidence_with_point {high_confidence_with_point}, high_confidence_no_point {high_confidence_no_point}")
        
        # Save image with boxes
        if len(suffix) > 0:
            img_filename = os.path.join(image_dir, f"heatmap_with_boxes_{suffix}.jpg")
            plt.figure()
            fig, ax = plt.subplots(1, 2, figsize=(15,5))
            if img is not None:
                ax[0].imshow(img, aspect='auto')
                for x, y in points:
                    ax[0].scatter([x], [y], color='w', s=20)
            im1 = ax[1].imshow(heatmap.T, cmap='jet', aspect='auto')
            #_ = fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
            for x, y in points:
                ax[1].scatter([x], [y], color='w', s=20)
            for boxes, colour in [(high_confidence_with_point, 'blue'), (high_confidence_no_point, 'red'), (low_confidence_with_point, 'purple')]:
                for bb in boxes:
                    rect = plt.Rectangle((bb[0], bb[1]), bb[2]-bb[0], bb[3]-bb[1], fill=False, edgecolor=colour, linewidth=3)
                    ax[1].add_patch(rect) 
            plt.title(f"Threshold {threshold:.2f}")
            plt.savefig(img_filename)
        return high_confidence_with_point, high_confidence_no_point, low_confidence_points, low_confidence_with_point
    
    def get_annotations_and_crops_from(self, image, heatmap, box_annotations, unknown_boxes):
        # Iterate through box_annotations and find the largest crop that doesn't overlap with unknown_boxes
        # Find all annotations within the large crop.
        crops = []
        annotations = []
        for i, ann_box in enumerate(box_annotations):
            # Find largest crop around ann_box up to unknown_boxes
            anns = []
            crop = self.large_crop_around_box(heatmap, ann_box, unknown_boxes, min_size=64)
            if crop is None:
                continue
            crops.append(crop)  
        
        crops = list(set([tuple(crop) for crop in crops]))
        for crop in crops:
            # Find box_annotations in that crop
            for j in range(len(box_annotations)):
                # Check if box is in crop
                obox = box_annotations[j]
                overlap = intersection_of_boxes(obox, crop)
                if overlap is not None:
                    anns.append(overlap)
            annotations.append(anns)
        return annotations, crops
    
    def clip_bbox_from_point_local_heatmap(self, img_array, x, y, heatmap_patch=1, n_heatmap_patch=512, threshold=0.5, suffix="", image_dir="./outputs"):
        big_patch_half = int(heatmap_patch * n_heatmap_patch / 2)
        big_patch = img_array[max(0,y-big_patch_half):min(y+big_patch_half,img_array.shape[0]), max(0,x-big_patch_half):min(x+big_patch_half,img_array.shape[1]), :]
        img_h, img_w = img_array.shape[:2]
        local_heatmap = self.generate_heatmap_from_anchors(big_patch, 
                                              #patch_size=heatmap_patch, 
                                              #windows=windows, 
                                              #stride=stride, 
                                              sizes=[32,64,128], strides=[32,64,128],
                                              image_dir=image_dir)
        y_patch, x_patch = min(big_patch_half,y), min(big_patch_half,x)
        bbox, likelihood = self.clip_bbox_from_point_heatmap(local_heatmap, 
                                                             x_patch, 
                                                             y_patch, 
                                                             heatmap_patch_size=1, #heatmap_patch,
                                                             threshold=threshold,
                                                             suffix=suffix,
                                                             img=big_patch)
        if bbox is not None:
            bbox = [bbox[0]+x-big_patch_half, bbox[1]+y-big_patch_half, bbox[2]+x-big_patch_half, bbox[3]+y-big_patch_half]
            bbox = [min(bbox[0], x), min(bbox[1], y), max(bbox[2], x), max(bbox[3], y)]
            bbox = [max(0, bbox[0]), max(0, bbox[1]), min(bbox[2], img_w-1), min(bbox[3], img_h-1)]
        return bbox, likelihood


    def find_local_bbox_from_heatmap(self, heatmap, x, y, heatmap_patch=1, n_heatmap_patch=512, threshold=0.8, suffix="", img=None, image_dir="./outputs"):
        big_patch_half = int(heatmap_patch * n_heatmap_patch / 2)
        img_w, img_h = heatmap.shape[:2]
        #local_heatmap = heatmap_patch[max(0,y-big_patch_half):min(y+big_patch_half,img_h), max(0,x-big_patch_half):min(x+big_patch_half,heatmap_patch.img_w), :]
        #y_patch, x_patch = min(big_patch_half,y), min(big_patch_half,x)
        bbox, likelihood = self.clip_bbox_from_point_heatmap(heatmap,
                                                             x,
                                                             y,
                                                             heatmap_patch_size=1, #heatmap_patch,
                                                             threshold=threshold,
                                                             suffix=suffix,
                                                             img=img)
        if bbox is not None:
            #bbox = [bbox[0]+x-big_patch_half, bbox[1]+y-big_patch_half, bbox[2]+x-big_patch_half, bbox[3]+y-big_patch_half]
            bbox = [min(bbox[0], x), min(bbox[1], y), max(bbox[2], x), max(bbox[3], y)]
            bbox = [max(0, bbox[0]), max(0, bbox[1]), min(bbox[2], img_w-1), min(bbox[3], img_h-1)]
        return bbox, likelihood


    def clip_bbox_from_point_heatmap(self, heatmap, x, y, heatmap_patch_size, threshold=0.5, suffix="", img=None, image_dir="./outputs"):
        img_filename = os.path.join(image_dir, f"point2box_{suffix}.jpg")
        x, y = x//heatmap_patch_size, y//heatmap_patch_size
        x, y = int(np.clip(0, heatmap.shape[1]-1, x)), int(np.clip(0, heatmap.shape[0]-1, y))
        max_x, max_y = find_max_location(heatmap, x, y) #todo: better search for local high?
        high = heatmap[max_y, max_x]
        bboxes = self.get_bboxes_from_heatmap(heatmap, threshold=.4)
        if len(bboxes) == 0:
            logger = logging.getLogger(name="sqbot")
            logger.info(f"No bboxes found from heatmap around point at {x}, {y}. Image saved to {img_filename}")
            closest_bbox = [0,0,heatmap.shape[0]-1, heatmap.shape[1]-1]
            title = f"No bboxes found for {x}, {y}, threshold={threshold}, high={high:.2f}"
        else:
            other_boxes = [b for b in bboxes if b[0]> x or b[1]>y or  b[2]<x or b[3]<y]
            bboxes = [b for b in bboxes if b[0]<=x and b[1]<=y and  b[2]>=x and b[3]>=y] # filter boxes that contain x,y
            closest_bbox, _ = closest_bounding_box(bboxes, max_x, max_y) #xyxy
            if closest_bbox is not None:
                closest_bbox = [b*heatmap_patch_size for b in closest_bbox]
                title = f"Bounding box found for {x}, {y}, threshold={threshold}, high={high:.2f} at {[int(p) for p in closest_bbox]}"
            else:
                title = f"No bboxes found for {x}, {y}, threshold={threshold}, high={high:.2f}"
        if len(suffix) > 0:
            logger = logging.getLogger(name="sqbot")
            logger.info(f"No bboxes found from heatmap around point at {x}, {y}. Image saved to {img_filename}")
            plt.figure()
            fig, ax = plt.subplots(1, 2, figsize=(15,5))
            if img is not None:
                ax[0].imshow(img, aspect='auto')
                ax[0].scatter([x], [y], color='b', s=20)
            im1 = ax[1].imshow(heatmap.T, cmap='jet', aspect='auto')
            ax[1].scatter([x], [y], color='white', s=20)
            #_ = fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
            if closest_bbox is not None:
                rect = plt.Rectangle((closest_bbox[0], closest_bbox[1]), closest_bbox[2]-closest_bbox[0], closest_bbox[3]-closest_bbox[1], 
                                                  fill=False, edgecolor='r', linewidth=3)
                ax[1].add_patch(rect)
            if other_boxes is not None:
                for ob in other_boxes:
                    rect = plt.Rectangle((ob[0], ob[1]), ob[2]-ob[0], ob[3]-ob[1], fill=False, edgecolor='g', linewidth=3)
                    ax[1].add_patch(rect)
            plt.title(title)
            plt.savefig(img_filename)
        return closest_bbox, high
    
    def large_crop_around_point(self, heatmap, x, y, heatmap_patch_size, threshold=0.5, min_size=64):
        x, y = x//heatmap_patch_size, y//heatmap_patch_size
        all_bboxes = self.get_bboxes_from_heatmap(heatmap, threshold=threshold, min_size=min_size)
        #bboxes = [b for b in all_bboxes if b[0]<=x and b[1]<=y and  b[2]>=x and b[3]>=y] # filter boxes that contain x,y
        closest_bbox, closest_index = closest_bounding_box(all_bboxes, x, y)
        if closest_bbox is None:
            return None, None
        del all_bboxes[closest_index]
        other_boxes = all_bboxes.copy()
        logger = logging.getLogger(name="sqbot")
        logger.debug(f"ClipPointFactory.large_crop_around_point closest_box {closest_bbox}, closest_index {closest_index}")
        crop = find_max_crop_around_bbox(closest_bbox, other_boxes, heatmap.shape[1], heatmap.shape[0])
        crop = [c*heatmap_patch_size for c in crop]
        if crop[2]-crop[0] < min_size or crop[3]-crop[1] < min_size:
            return None, None
        other_boxes = [[c*heatmap_patch_size for c in bb] for bb in other_boxes]
        return crop, other_boxes

    
    def large_crop_around_box(self, heatmap, target_box, bounding_boxes, min_size=64):
        img_w, img_h = heatmap.shape[:2]
        crop = find_max_crop_around_bbox(target_box, bounding_boxes, heatmap.shape[1], heatmap.shape[0])
        if crop is None:
            return None
        if crop[2]-crop[0] < min_size or crop[3]-crop[1] < min_size:
            return None
        if crop[3] >= (img_h-1) and crop[2] >= (img_w-1) and crop[0]<1 and crop[1]<1:
            return None
        return crop
        
    def get_bboxes_from_heatmap(self, heatmap, threshold=0.8, min_size=16, method="contours"):
        if method == "find_objects":
            filtered_array = heatmap > threshold
            labeled_array, num_features = label(filtered_array)
            bounding_boxes = find_objects(labeled_array)
            bounding_boxes = [[b[1].start, b[0].start, b[1].stop, b[0].stop] for b in bounding_boxes]
        elif method == "contours":
            bounding_boxes = []
            _, thresholded = cv2.threshold(heatmap, threshold, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresholded.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x,y,w,h = cv2.boundingRect(cnt)
                #bounding_boxes.append([x,y,x+w,y+h])
                bounding_boxes.append([y,x,y+h,x+w])
        bounding_boxes = remove_small_boxes(bounding_boxes, min_size=min_size)
        return bounding_boxes

    def generate_heatmap(self, img: np.ndarray, patch_size=16, windows=[8,16], stride=2, image_dir="./outputs", suffix=""):
        # build image patches for detection
        transform = transforms.ToTensor()
        img = transform(img) # channels * height * width
        img_patches = get_patches(img, patch_size)
        heatmap = torch.zeros(img_patches.shape[1], img_patches.shape[2])
        for w in windows:
            heatmap += self.get_scores(img_patches, window=w, stride=stride, patch_size=patch_size)
        heatmap = heatmap/len(windows)
        
        if len(suffix) > 0:
            image = np.moveaxis(img.data.numpy(), 0, -1)
            plt.figure()
            fig, ax = plt.subplots(1, 2, figsize=(15,5))
            ax[0].imshow(image, aspect='auto')
            im1 = ax[1].imshow(heatmap.T, cmap='jet', aspect='auto')
            #_ = fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
            fig.savefig(os.path.join(image_dir, f"heatmap_{suffix}.jpg"))
            np.save(os.path.join(image_dir, f"heatmap_{suffix}.npy"), heatmap)
        return heatmap.numpy()
    
    
    def generate_heatmap_from_anchors(self, img: np.ndarray, sizes=[64,128], strides=[32, 64], aspects=[1.0], smooth_threshold=0.2, image_dir="./outputs", suffix=""):
        transform = transforms.ToTensor()
        img = transform(img).to(self.device)       
        anchor_generator = DefaultAnchorGenerator(sizes=sizes, aspect_ratios=aspects, strides=strides)
        grid_sizes = [[img.shape[1]/s, img.shape[2]/s] for s in strides]
        anchor_boxes = anchor_generator._grid_anchors(grid_sizes)
        all_boxes = []
        for boxes in anchor_boxes:
            all_boxes.extend(boxes)
        classes = self.pos_prompts + self.neg_prompts
        
        scores = torch.zeros(img.shape[2], img.shape[1])
        runs = torch.zeros(img.shape[2], img.shape[1])
        batch_size = 64
        for batch in tqdm(range(0, len(all_boxes), batch_size)):
            batch_images = []
            batch_boxes = []
            for b in all_boxes[batch:min(batch+batch_size, len(all_boxes))]:
                b = [max(0,b[0]), max(0,b[1]), min(b[2],img.shape[2]), min(b[3],img.shape[1])]
                b = [int(p) for p in b]
                if b[2]-b[0] > 0 and b[3]-b[1] > 0:
                    batch_images.append(img[:, b[1]:b[3], b[0]:b[2]])
                    batch_boxes.append(b)
            
            with torch.no_grad():
                inputs = self.processor(
                    images=batch_images, # image trasmitted to the model
                    return_tensors="pt", # return pytorch tensor
                    text=classes, # text trasmitted to the model
                    padding=True,
                    do_rescale=False
                ).to(self.device) # move to device if possible
                score = self.model(**inputs).logits_per_image #.item()
            
            #score = torch.mean(score[:,:len(self.pos_prompts)]).item()  # apply softmax to get probabilities
            prob = torch.vstack([torch.mean(score[:, :len(self.pos_prompts)], dim=1), torch.mean(score[:, len(self.pos_prompts):], dim=1)]).softmax(dim=0)
            batch_scores = prob[0]
            
            for i, b in enumerate(batch_boxes):
                scores[b[0]:b[2], b[1]:b[3]] += batch_scores[i].cpu()
                runs[b[0]:b[2], b[1]:b[3]] += 1

        scores = scores/runs
        #scores = np.clip(scores-smooth_threshold, 0, np.inf)
        heatmap = (scores - scores.min()) / (scores.max() - scores.min())
        
        if len(suffix) > 0:
            image = np.moveaxis(img.data.cpu().numpy(), 0, -1)
            plt.figure()
            fig, ax = plt.subplots(1, 2, figsize=(15,5))
            ax[0].imshow(image, aspect='auto')
            im1 = ax[1].imshow(heatmap.T, cmap='jet', aspect='auto')
            #_ = fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
            fig.savefig(os.path.join(image_dir, f"heatmap_from_anchors_{suffix}.jpg"))
            np.save(os.path.join(image_dir, f"heatmap_{suffix}.npy"), heatmap.numpy())

        return heatmap.numpy()
    
    def get_scores(self, img_patches, window=6, stride=1, patch_size=32, smooth_threshold=0.4):
        # initialize scores and runs arrays
        scores = torch.zeros(img_patches.shape[1], img_patches.shape[2])
        runs = torch.ones(img_patches.shape[1], img_patches.shape[2])
        classes = self.pos_prompts + self.neg_prompts
    
        # iterate through patches
        for Y in tqdm(range(0, img_patches.shape[1]-window+1, stride)):
            for X in range(0, img_patches.shape[2]-window+1, stride):
                # initialize array to store big patches
                big_patch = torch.zeros(patch_size*window, patch_size*window, 3)
                # get a single big patch
                patch_batch = img_patches[0, Y:Y+window, X:X+window]
                # iteratively build all big patches
                for y in range(window):
                    for x in range(window):
                        big_patch[y*patch_size:(y+1)*patch_size, x*patch_size:(x+1)*patch_size, :] = patch_batch[y, x].permute(1, 2, 0)
                inputs = self.processor(
                    images=big_patch, # image trasmitted to the model
                    return_tensors="pt", # return pytorch tensor
                    text=classes, # text trasmitted to the model
                    padding=True,
                    do_rescale=False
                ).to(self.device) # move to device if possible
            
                score = self.model(**inputs).logits_per_image #.item()
                
                #score = torch.mean(score[:,:len(self.pos_prompts)]).item()  # apply softmax to get probabilities
                prob = torch.tensor([torch.mean(score[:, :len(self.pos_prompts)], dim=1), torch.mean(score[:, len(self.pos_prompts):], dim=1)]).unsqueeze(dim=0).softmax(dim=1)
                score = prob[0][0].item()
                # sum up similarity scores
                scores[Y:Y+window, X:X+window] += score
                # calculate the number of runs 
                runs[Y:Y+window, X:X+window] += 1
        # calculate average scores
        scores /= runs
        # clip scores
        #for _ in range(3):
        #    scores = np.clip(scores-scores.mean(), 0, np.inf)
        scores = np.clip(scores-smooth_threshold, 0, np.inf)
        # normalize scores
        scores = (scores - scores.min()) / (scores.max() - scores.min())
        return scores

def closest_bounding_box(boxes, x, y):
    # From a list of bounding boxes in [x0, y0, x1, y1] format
    # find the box closest to point x, y using euclidean distance
    # to box centres.
    if len(boxes) == 0:
        return None, None
    boxes = np.array(boxes)
    point = np.array((x, y))
    centers = np.array([((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2) for bbox in boxes])
    distances = np.linalg.norm(centers - point, axis=1)
    closest_index = np.argmin(distances)
    return boxes[closest_index], closest_index



def mask_to_polygon(mask, tolerance=3.0):
    contours = measure.find_contours(mask, 0.5, positive_orientation='low')
    polygons = []
    for contour in contours:
        contour = np.flip(contour, axis=1)
        simplified_contour = measure.approximate_polygon(contour, tolerance)
        polygons.append(simplified_contour.tolist())

    return polygons

def polygon_to_bbox(polygon, format="xyxy"):
    min_x = int(np.min([p[0] for p in polygon]))
    max_x = int(np.max([p[0] for p in polygon]))
    min_y = int(np.min([p[1] for p in polygon]))
    max_y = int(np.max([p[1] for p in polygon]))
    if format == "xyxy":
        return [min_x, min_y, max_x, max_y]
    elif format == "xywh":
        return [min_x, min_y, max_x - min_x, max_y - min_y]
    
def is_point_inside_box(xy, box_xyxy):
    [x1, y1, x2, y2] = box_xyxy
    x, y = xy
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)
    return left <= x <= right and top <= y <= bottom


def check_bbox_overlap(box1, box2):
    x0_1, y0_1, x1_1, y1_1 = box1
    x0_2, y0_2, x1_2, y1_2 = box2
    overlap_x0 = max(x0_1, x0_2)
    overlap_y0 = max(y0_1, y0_2)
    overlap_x1 = min(x1_1, x1_2)
    overlap_y1 = min(y1_1, y1_2)
    return overlap_x0 < overlap_x1 and overlap_y0 < overlap_y1

def intersection_of_boxes(box1, box2):
    x0_1, y0_1, x1_1, y1_1 = box1
    x0_2, y0_2, x1_2, y1_2 = box2
    overlap_x0 = max(x0_1, x0_2)
    overlap_y0 = max(y0_1, y0_2)
    overlap_x1 = min(x1_1, x1_2)
    overlap_y1 = min(y1_1, y1_2)

    # Check if there is an actual overlap
    if overlap_x0 < overlap_x1 and overlap_y0 < overlap_y1:
        return [overlap_x0, overlap_y0, overlap_x1, overlap_y1]
    else:
        return None

def find_max_crop_around_bbox(tgt_bbox, other_boxes, img_height, img_width):
    logger = logging.getLogger(name="sqbot")
    bounds = [0, 0, img_width-1, img_height-1]    
    new_max_crop = [None] * 4
    test_crop = tgt_bbox.copy()
    test_crop = [c-1 for c in test_crop]
    for loop in range(max(img_height, img_width)):
        # Increase size of crop box on each side and check for overlaps with other boxes
        for i, change in enumerate([-1, -1, 1, 1]):
            if new_max_crop[i] is None:
                test_crop[i] = test_crop[i] + change
                indexes_overlapped = []
                for j, bbox in enumerate(other_boxes):
                    if check_bbox_overlap(test_crop, bbox):
                        # Check if overlap is on the side we're testing (based on i)
                        if (change < 0 and bbox[i+2] > test_crop[i]) or (change > 0 and bbox[i-2] < test_crop[i]):
                            new_max_crop[i] = int(test_crop[i])
                            indexes_overlapped += [j]
                            #logger.debug(f"New Max Crop Overlap: {new_max_crop}")
                # Check if it's gone out of bounds.
                if change < 0 and test_crop[i] < 0:
                    new_max_crop[i] = 0
                if change > 0 and test_crop[i] > bounds[i]:
                    new_max_crop[i] = bounds[i]
                # Remove new overlapping boxes carefully
                other_boxes = [item for i, item in enumerate(other_boxes) if i not in indexes_overlapped]
        if not any(x is None for x in new_max_crop):
            break
    logger.debug(f"Found max crop: {new_max_crop} in {loop} iterations.")
    return new_max_crop


def get_surrounding_patch_coords(img_array, x, y, stride=16, patch_range=[48, 256, 24]):
    patch_coordinates=[]
    for patch_size in range(patch_range[0], patch_range[1], patch_range[2]):
    # window slides from top to bottom
        steps = patch_size//stride
        for Y in range(steps):
            # window slides from left to right
            for X in range(steps):
                # initialize an empty big_patch array
                x0 = max(x - (steps-X)*stride, 0)
                y0 = max(y - (steps-Y)*stride, 0)
                x1 = min(x + X*stride, img_array.shape[1])
                y1 = min(y + Y*stride, img_array.shape[0])
                coords = [x0, y0, x1, y1]
                patch_coordinates.append([int(c) for c in coords])

    return patch_coordinates

def get_patch_img(img_array, x0, y0, x1, y1):
    return img_array[
             y0:y1,
             x0:x1,
             :]


def get_patches(img, patch_size=32):
    # add extra dimension for later calculations
    img_patches = img.unfold(0,3,3)
    # break the image into patches (in height dimension)
    img_patches = img_patches.unfold(1, patch_size, patch_size)
    # break the image into patches (in width dimension)
    img_patches = img_patches.unfold(2, patch_size, patch_size)
    return img_patches





def generate_caption(image_path, model, device):
    image = Image.open(image_path).convert("RGB")
    image_input = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        caption = clip.tokenize(["a photo of a dog"]).to(device)
        caption_features = model.encode_text(caption)


    similarity = (100.0 * image_features @ caption_features.T).softmax(dim=-1).squeeze(0)
    _, caption_ids = similarity.topk(5)

    caption_texts = []
    for caption_id in caption_ids.tolist():
        caption_texts.append(clip.decode(caption_id))

    return caption_texts

colors = ['#FAFF00', '#8CF1FF']




def get_box(scores, patch_size=32, threshold=0.5):
    detection = scores > threshold
    # find box corners
    y_min, y_max = np.nonzero(detection)[:,0].min().item(), np.nonzero(detection)[:,0].max().item()+1
    x_min, x_max = np.nonzero(detection)[:,1].min().item(), np.nonzero(detection)[:,1].max().item()+1
    # convert from patch co-ords to pixel co-ords
    y_min *= patch_size
    y_max *= patch_size
    x_min *= patch_size
    x_max *= patch_size
    # calculate box height and width
    height = y_max - y_min
    width = x_max - x_min
    return x_min, y_min, width, height


def remove_small_boxes(boxes, min_size=16):
    ws = [b[2]-b[0] for b in boxes]
    hs = [b[3]-b[1] for b in boxes]
    return [b for i, b in enumerate(boxes) if ws[i] >= min_size and hs[i] >= min_size]
    


def local_minimum(tensor, max_pos):
    x, y = max_pos
    min_val = tensor[x, y]
    min_pos = (x, y)
    
    min_x_left = min_val
    for i in range(min_pos[0], 0, -1):
        if tensor[y, i] < min_x_left:
            min_x_left = tensor[y, i]
        else:
            break
    for i in range(max(0, x-1), min(tensor.shape[0], x+2)):
        for j in range(max(0, y-1), min(tensor.shape[1], y+2)):
            if tensor[i, j] < min_val:
                min_val = tensor[i, j]
                min_pos = (i, j)
    return min_pos


def find_max_location(scores, x, y):
    surroundings = [[-1,-1], [-1, 0], [-1,1], [0,-1], [0,1], [1,-1], [1,0], [1,1]]
    temp = scores[y, x]
    last_temp = 1.0
    i = 0
    while abs(last_temp - temp) > 1e-3 and i < 100:
        #logger = logging.getLogger(name="sqbot")
        #logger.debug(f"{scores.shape}, {[[np.clip(y + s[0], 0, scores.shape[1]), np.clip(x + s[1], 0, scores.shape[0])] for s in surroundings]}")
        temps = [scores[np.clip(y+s[0], 0, scores.shape[0]-1), np.clip(x+s[1], 0, scores.shape[1]-1)] for s in surroundings]
        idx_max = np.argmax(temps)
        if temps[idx_max] > temp:
            temp = temps[idx_max]
            x, y = x + surroundings[idx_max][1], y + surroundings[idx_max][0]
        else:
            return x, y
        #logger.debug(f"{i}, {x}, {y}, {temp}")
        i += 1    
    return x, y

def crop_around_hotspot(heatmap, max_x, max_y, threshold=0):
    grad_0, grad_1 = np.gradient(heatmap)
    
    def get_index_below_threshold(array, threshold=0, window=3):
        smoothed = np.convolve(array, np.ones(window)/window, mode='valid')
        #print(smoothed)
        for i, value in enumerate(smoothed):
            if value < threshold:
                return i + window
        return i + window  
    
    h, w = heatmap.shape
    buffer = 5
    # Get gradients to edge
    g = np.mean(grad_0[0:max_y, max(0,max_x-buffer):min(w, max_x+buffer)], axis=1)
    y0 = max_y - get_index_below_threshold(g, threshold=threshold)
    g = np.mean(grad_0[max_y:, max(0,max_x-buffer):min(w, max_x+buffer)], axis=1) 
    y1 = max_y + get_index_below_threshold(g*-1, threshold=threshold)
    g = np.mean(grad_1[max(0, max_y-buffer): min(h, max_y+buffer), :max_x], axis=0)
    x0 = max_x - get_index_below_threshold(g, threshold=threshold)
    g = np.mean(grad_1[max(0, max_y-buffer): min(h, max_y+buffer), max_x:], axis=0)
    x1 = max_x + get_index_below_threshold(g*-1, threshold=threshold)
    
    return x0, y0, x1, y1

from PIL import Image, ImageDraw, ImageFont

def join_images_horizontally_with_headings(images, headings, text_height=16):
    # Determine the maximum height among all images
    images = [Image.fromarray(img) for img in images]
    max_height = max(img.height for img in images)
    
    # Load a default font
    font = ImageFont.load_default()
    
    # Calculate the height needed for the headings
    heading_height = text_height #max(font.getsize(heading)[1] for heading in headings)
    
    # Resize images to have the same height while maintaining aspect ratio
    resized_images = []
    for img in images:
        aspect_ratio = img.width / img.height
        new_width = int(max_height * aspect_ratio)
        resized_images.append(img.resize((new_width, max_height)))
    
    # Calculate the total width of the final image
    total_width = sum(img.width for img in resized_images)
    
    # Create a new blank image with space for headings
    new_image = Image.new('RGB', (total_width, max_height + heading_height), (255, 255, 255))
    
    # Create a drawing context
    draw = ImageDraw.Draw(new_image)
    
    # Paste each resized image and draw its heading
    current_x = 0
    for img, heading in zip(resized_images, headings):
        #text_width, text_height = draw.textsize(heading, font=font)
        #text_x = current_x + (img.width - text_width) // 2
        draw.text((current_x, 0), heading, fill="black", font=font)
        new_image.paste(img, (current_x, heading_height))
        current_x += img.width
    
    return new_image


if False:

    p = "PR_20110615_074245_676_LC16.jpg"
    dataset_dir = "./datasets/redcup"
    image_paths = sorted(glob(os.path.join(dataset_dir, "PR*")))
    transform = transforms.ToTensor()

    red_cup_prompts = [" red pink heart shaped object in most of the picture", "a red pink frosted doughnut in most of the picture", "a pink frisbee in most of the picture", " a red disc with a hole in the middle in most of the picture"]
    coral_prompts = ["only Orange branch like coral with nothing else", "only orange branches in most of the picture over some sand", "only orange coral sticks in most of the picture"]
    neg_classes = ["sandy rocky surface", "sand and rock surface with some debris", "a blurry photo with part of some stuff in it"]
    pos_classes = red_cup_prompts
    classes = pos_classes + neg_classes

    model, processor, device = get_clip_model(access_token)

    # clip model
    #model, preprocess = clip.load("RN50", device=device)

    print(device)
## Heatmap for prompt
if False:
    for p in image_paths:   
        img = Image.open(p).convert("RGB")
        img = transform(img)
        scores = detect([pos_classes], img, neg_classes=neg_classes, windows=[4,8], stride=1, patch_size=16)
    




## Find Bounding Box for points (saved proposals)
if False:

    scores = []
    for p in tqdm(image_paths):
        img = Image.open(p).convert("RGB")
        #img = transform(img)    
        inputs = processor(
            images=img, # image trasmitted to the model
            return_tensors="pt", # return pytorch tensor
            text=classes, # text trasmitted to the model
            padding=True
        ).to(device) # move to device if possible
    
        score = model(**inputs).logits_per_image #.item()
        
        #score = torch.mean(score[:,:len(prompts)]).item()  # apply softmax to get probabilities
        prob = torch.tensor([torch.mean(score[:, :len(pos_classes)], dim=1), torch.mean(score[:, len(pos_classes):], dim=1)]).unsqueeze(dim=0).softmax(dim=1)
        score = prob[0][0].item()
        # sum up similarity scores
        scores.append(score)
    
    scores = np.array(scores)
    top_idx = np.argmax(scores)
    
    k = 3
    
    # Get indices of the top k values
    images = []
    headings = []
    top_k_indices = np.argsort(scores)[-k:][::-1]
    bottom_k_indices = np.argsort(scores)[:k][::-1]
    for idx in np.hstack([top_k_indices, bottom_k_indices]):
        print(idx, scores[idx], image_paths[idx])
        images.append(Image.open(image_paths[idx]).convert("RGB"))
        headings.append(f"{scores[idx]:.2f}")
        #plt.imshow(Image.open(image_paths[idx]).convert("RGB"))
        #plt.title(f"Prob {scores[idx]} Image {image_paths[idx]}")
        #plt.show()
      
    for idx in range(len(scores)):
        print(idx, scores[idx], image_paths[idx])    
    
    joined_image = join_images_horizontally_with_headings(images, headings)
    joined_image.save(os.path.join(dataset_dir, "joined.jpg"))
    
    #min_pos = local_minimum(scores, (x_scaled, y_scaled))
## Prompt engineering for examplars
if False:
    examplar_paths = glob(os.path.join(dataset_dir, "neg_pa*"))
    new_captions = []
    model, _, transform = open_clip.create_model_and_transforms(
        model_name="coca_ViT-B-32",
        pretrained="mscoco_finetuned_laion2b_s13b_b90k", 
    )
    model.cuda().eval()
    for path_name in tqdm(examplar_paths):
        im = Image.open(path_name).convert("RGB")
        im = transform(im).unsqueeze(0).cuda()
        with torch.no_grad(), torch.cuda.amp.autocast():
            generated = model.generate(im)
        caption = open_clip.decode(generated[0]).split("<end_of_text>")[0].replace("<start_of_text>", "")[:-2]
        new_captions.append(caption)
    print(new_captions)
    
def get_anchor_boxes():
    from detectron2.modeling.anchor_generator import DefaultAnchorGenerator
    anc = DefaultAnchorGenerator(
        sizes=[[32], [64], [128], [256], [512]], 
        aspect_ratios=[[0.5, 1.0, 2.0]], 
        strides=[4, 8, 16, 32, 64]
    )
    return anc