
import os
from glob import glob
import clip
import torch
from PIL import Image
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from torchvision import transforms
import numpy as np
from tqdm.auto import tqdm
import matplotlib.patches as patches
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
        

from transformers import CLIPProcessor, CLIPModel, CLIPVisionModel, CLIPConfig
import clip
#import open_clip
import torch
import requests

access_token = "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"

def get_clip_model(access_token, model_id="openai/clip-vit-base-patch32"):
    # define processor and model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # CLIPModel
    model = CLIPModel.from_pretrained(model_id, token=access_token)
    processor = CLIPProcessor.from_pretrained(model_id, token=access_token)
    model.to(device)
    return model, processor, device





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




def clip_bbox_from_point(img_array, x, y, model, processor, pos_prompts, neg_prompts, stride=16, patch_range=[24, 256, 48], name="", image_dir="./outputs"):

    # generate patches to iterate through
    scores = []
    classes = pos_prompts + neg_prompts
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
            [torch.mean(score[:, :len(pos_prompts)], dim=1), torch.mean(score[:, len(pos_prompts):], dim=1)]).unsqueeze(
            dim=0).softmax(dim=1)
        score = prob[0][0].item()
        # sum up similarity scores
        scores.append(score)

    scores = np.array(scores)
    idx_max = np.argmax(scores)


    if len(name) > 0: # use name to indicate whether to save this image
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
        joined_image.save(os.path.join(image_dir, f"point2box_{name}.jpg"))
    return trial_patch_coords[idx_max], scores[idx_max]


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

def get_patches(img, patch_size=32):
    # add extra dimension for later calculations
    img_patches = img.unfold(0,3,3)
    # break the image into patches (in height dimension)
    img_patches = img_patches.unfold(1, patch_size, patch_size)
    # break the image into patches (in width dimension)
    img_patches = img_patches.unfold(2, patch_size, patch_size)
    return img_patches

def get_scores(img_patches, pos_classes, window=6, stride=1, patch_size=32, neg_classes=["sandy rocky surface", "sand and rock surface with some debris", ]):
    # initialize scores and runs arrays
    scores = torch.zeros(img_patches.shape[1], img_patches.shape[2])
    runs = torch.ones(img_patches.shape[1], img_patches.shape[2])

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
            classes = pos_classes + neg_classes
            
            
            inputs = processor(
                images=big_patch, # image trasmitted to the model
                return_tensors="pt", # return pytorch tensor
                text=classes, # text trasmitted to the model
                padding=True,
                do_rescale=False
            ).to(device) # move to device if possible
        
            score = model(**inputs).logits_per_image #.item()
            
            #score = torch.mean(score[:,:len(pos_classes)]).item()  # apply softmax to get probabilities
            prob = torch.tensor([torch.mean(score[:, :len(pos_classes)], dim=1), torch.mean(score[:, len(pos_classes):], dim=1)]).unsqueeze(dim=0).softmax(dim=1)
            score = prob[0][0].item()
            
            # sum up similarity scores
            scores[Y:Y+window, X:X+window] += score
            # calculate the number of runs 
            runs[Y:Y+window, X:X+window] += 1
    # calculate average scores
    scores /= runs
    # clip scores
    for _ in range(3):
        scores = np.clip(scores-scores.mean(), 0, np.inf)
    # normalize scores
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    return scores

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

def detect(targets, img, patch_size=32, windows=[6], stride=32, neg_classes=["photo taken from the top of a blurry sandy floor"]):
    # build image patches for detection
    img_patches = get_patches(img, patch_size)
    # convert image to format for displaying with matplotlib
    image = np.moveaxis(img.data.numpy(), 0, -1)
    # initialize plot to display image + bounding boxes
    #ax.imshow(image)
    # process image through object detection steps
    for i, prompts in enumerate(targets):
        all_scores = torch.zeros(img_patches.shape[1], img_patches.shape[2])
        for w in windows:
            all_scores += get_scores(img_patches, prompts, window=w, stride=stride, patch_size=patch_size, neg_classes=neg_classes)
        all_scores = all_scores/len(windows)
        fig, ax = plt.subplots(1, 2, figsize=((img_patches.shape[2])*0.5 *2, (img_patches.shape[1])*0.5))
        ax[0].imshow(image, aspect='auto')
        im1 = ax[1].imshow(all_scores, cmap='jet', aspect='auto')
        fig.colorbar(im1, ax=ax[1])

        #x, y, width, height = get_box(scores, patch_size, threshold)
        # create the bounding box

        #rect = patches.Rectangle((x, y), width, height, linewidth=3, edgecolor=colors[i], facecolor='none')
        # add the patch to the Axes
        #ax.add_patch(rect)
        plt.show()
    return all_scores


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