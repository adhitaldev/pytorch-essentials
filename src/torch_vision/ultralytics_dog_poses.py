"""
Contains definitions utility functions that are used to work with the Ultralytics
 dog pose dataset.
"""
import ast
import numpy as np
import os
from pathlib import Path

hrnet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
hrnet_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DOG_POSE_FLIP_PAIRS = [
    (0, 6),  # L_Front_Paw  <-> R_Front_Paw
    (1, 7),  # L_Front_Knee <-> R_Front_Knee
    (2, 8),  # L_Front_Elbow <-> R_Front_Elbow
    (3, 9),  # L_Rear_Paw   <-> R_Rear_Paw
    (4, 10),  # L_Rear_Hock  <-> R_Rear_Hock
    (5, 11),  # L_Rear_Stifle <-> R_Rear_Stifle
    (14, 15),  # L_Ear        <-> R_Ear
    (18, 19),  # L_Eye        <-> R_Eye
]

def get_annotation_dict_from_dog_pose_images(annotation_dir):
    """
    Reads through the annotation jsons in the annotation folder
    and returns a annotation dictionary
    {'img1.jpg': {'keypoints':[kp0_x1, kp0_y1, kp0_viz, kp1_x1, kp2_y1, kp2_viz], 'class_id': 0}, 'img2.jpg': ...}
    """
    annotations_dict = {}
    for filename in sorted(os.listdir(annotation_dir)):
        if not filename.lower().endswith('.json'):
            continue

        json_path = Path(os.path.join(annotation_dir, filename))
        base_name = json_path.stem
        #print(f"filename: {filename} basename {base_name}")
        with open(json_path, 'r') as f:
            payload = f.read()
            payload = ast.literal_eval(payload)

        if isinstance(payload, dict) and 'pose' in payload:
            pose = payload['pose']
        elif isinstance(payload, list):
            pose = payload
        else:
            pose = [payload]

        for keypoints in pose:
            kpts = keypoints[5: ] # Skip the first 5 values which are classid and 4 for bounding box
            #print(f"Keypoints : {kpts} type: {type(kpts)} total: {len(kpts)}")
            assert len(kpts) == 72 # dog pose dataset has 24 keypoints and each has x, y, and visibility
            keypts_class_map = {'keypoints':  kpts, 'class_id': 0 }
            annotations_dict[base_name] = keypts_class_map
    return annotations_dict

def get_idx_keypoints_dog_pose_dataset():
    """
    Returns the idx to keypoints of the dog pose dataset
    """
    idx_to_keypts = {
        0: 'front_left_paw', 
        1: 'front_left_knee',
        2: 'front_left_elbow',
        3: 'rear_left_paw',
        4: 'rear_left_knee',
        5: 'rear_left_elbow',
        6: 'front_right_paw',
        7: 'front_right_knee',
        8: 'front_right_elbow',
        9: 'rear_right_paw',
        10: 'rear_right_knee',
        11: 'rear_right_elbow',
        12: 'tail_start',
        13: 'tail_end',
        14: 'left_ear_base',
        15: 'right_ear_base',
        16: 'nose',
        17: 'chin',
        18: 'left_ear_tip',
        19: 'right_ear_tip',
        20: 'left_eye',
        21: 'right_eye',
        22: 'withers',
        23: 'throat'
        }
    return idx_to_keypts

def get_idx_class_dog_pose_dataset():
    """
    Returns the idx to class of the dog pose dataset
    """
    idx_to_class = {
        0: 'dog'
    }
    return idx_to_class