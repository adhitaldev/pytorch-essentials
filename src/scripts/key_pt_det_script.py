"""
Driver script for running the keypoint detector.
"""
import ast
import torch
import argparse
import json
from pathlib import Path
import numpy as np
import os
from PIL import Image
from torchvision.transforms import v2 as V2T
from torch.utils.data import Dataset, DataLoader
import torch_vision.keypt_hrnet_w32 as kphrnet
from torch_vision.keypt_config import KeyPtConfig
from  torch_vision.keypt_hrnet_dataset import HRnetKeypointDetectionDataset
from torch_vision.keypt_hrnet_runner import HrNet32KeyPtDetectionRunner
from torch_vision.keypt_utils import  load_keypts_env, generate_class_keypoints_from_json
from torch_vision.ultralytics_dog_poses import get_annotation_dict_from_dog_pose_images, DOG_POSE_FLIP_PAIRS
from utils.model_utils import write_to_csv
from torch_vision.keypt_annotation_utils import create_annotation_dict

image_extensions = ('.jpg', '.jpeg','.png')
supported_models = ("hrnet_w32") 
FILE="File"
INFERENCE_OUTPUT_FOLDER="inference_output"
INFERENCE_OUTPUT_FILE="inferences.csv"
INFERENCE_TIME="InferenceTime"
IN_H, IN_W = 256, 192
DISTANCE_THRESHOLD=8.0
CONFIDENCE_THRESHOLD=0.10

hrnet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
hrnet_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
keypts_training = {'dog_poses'}

def run_keypt_detection_training():
    load_keypts_env()
    id = os.getenv("KEYPT_DETECTION_ID")
    if id not in keypts_training:
        raise ValueError(f"Invalid keypoint training id {id}. Please use of of the following: {keypts_training}")
    
    train_img_dir = os.getenv("KEYPT_DETECTION_TRAIN_IMAGES_PATH")
    train_anno_dir = os.getenv("KEYPT_DETECTION_TRAIN_ANNOTATIONS_PATH")
    val_img_dir = os.getenv("KEYPT_DETECTION_VALIDATE_IMAGES_PATH")
    val_anno_dir = os.getenv("KEYPT_DETECTION_VALIDATE_ANNOTATIONS_PATH")
    batch_size = int(os.getenv("KEYPT_DETECTION_BATCH_SIZE", 8))
    num_epochs = int(os.getenv("KEYPT_DETECTION_NUM_EPOCHS", 2))
    learning_rate = float(os.getenv("KEYPT_DETECTION_LEARNING_RATE", 0.0001))
    num_epochs = int(os.getenv("KEYPT_DETECTION_NUM_EPOCHS", 2))
    output_path = os.getenv("KEYPT_DETECTION_OUTPUT_PATH")
    samples = int(os.getenv("KEYPT_DETECTION_NUM_SAMPLES"))
    comparisions = int(os.getenv("KEYPT_DETECTION_COMPARISION_SAMPLES"))
    class_keypts_file = os.getenv("KEYPT_DETECTION_CLASS_KEYPTS_JSON", None)
    input_height = int(os.getenv("KEYPT_DETECTION_IMG_INPUT_HEIGHT", IN_H))
    input_width = int(os.getenv("KEYPT_DETECTION_IMG_INPUT_WIDTH", IN_W))
    dist_threshold = float(os.getenv("KEYPT_DETECTION_PX_DISTANCE_THRESHOLD", DISTANCE_THRESHOLD))
    score_threshold = float(os.getenv("KEYPT_DETECTION_SCORE_THRESHOLD", CONFIDENCE_THRESHOLD))
    quick_test_iterations=int(os.getenv("KEYPT_DETECTION_QUICKTEST_ITERATIONS", -1))
    ds_mean = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_MEAN", "[0.485, 0.456, 0.406]"))
    ds_std = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_STD", "[0.229, 0.224, 0.225]"))
    sigma = int(os.getenv("KEYPT_GAUSSIAN_RADIUS_SIGMA", 2))
    print(f"Class keypts file: {class_keypts_file}")
    idx_to_classes, idx_to_keypoints = generate_class_keypoints_from_json(class_keypts_file)

    train_anno_dict = _get_dataset_specific_annotation(id, train_anno_dir)
    val_anno_dict = _get_dataset_specific_annotation(id, val_anno_dir)
    flip_pairs = _get_dataset_specific_flip_pairs(id)

    kpt_config = KeyPtConfig(
        training_id=id, 
        train_img_dir=train_img_dir,
        train_anno_map=train_anno_dict,
        val_img_dir=val_img_dir,
        val_anno_map=val_anno_dict,
        ds_mean=ds_mean,
        ds_std=ds_std,
        idx_to_classes=idx_to_classes,
        idx_to_keypts=idx_to_keypoints,
        input_size=(input_height, input_width),
        batch_size=batch_size,
        score_threshold=score_threshold,
        dist_threshold=dist_threshold,
        flip_idx_pairs=flip_pairs,
        sigma=sigma,
        train_transforms=None,
        val_transforms=None,
        epochs=num_epochs,
        num_display_samples=samples,
        num_comparison_imgs=comparisions,
        output_path=output_path,
        quick_test_iterations=quick_test_iterations
    )

    kpt_runner = HrNet32KeyPtDetectionRunner(kpt_config)
    kpt_runner.run_keydet_training()


def _get_dataset_specific_annotation(train_id, annodir):
    """
    Hack to read annotations depending on the dataset as each dataset provides different file formats
    for specific annotations
    """
    if train_id == "dog_poses":
        anno_dict = get_annotation_dict_from_dog_pose_images(annodir)
    elif train_id == "foilcenter":
        anno_dict = create_annotation_dict(Path(annodir))
    else:
        anno_dict = {0: 'UnknownClass'}
    return anno_dict

def _get_dataset_specific_flip_pairs(train_id):
    """
    Hack to get index pairt that can be fliiped with horiozntal flipping during training.
    """
    if train_id == "dog_poses":
        return DOG_POSE_FLIP_PAIRS
    return []

def evaluate_per_keypoint_errors(model_path, model_type="hrnet_w32", pck_thresh=16.0):
    """
    Evaluates the per keypoint error by creating the model
    and then passing on to the core function.
    """
    print(f"Evaluating per keypoint errors on {model_path}")
    if model_type not in supported_models:
        raise ValueError(f"Unsupported model type: {model_type}. Supported models are: {supported_models}")
    
    # Load the envs
    load_keypts_env()
    id = os.getenv("KEYPT_DETECTION_ID")
    val_img_dir = os.getenv("KEYPT_DETECTION_VALIDATE_IMAGES_PATH")
    val_anno_dir = os.getenv("KEYPT_DETECTION_VALIDATE_ANNOTATIONS_PATH")
    class_keypts_file = os.getenv("KEYPT_DETECTION_CLASS_KEYPTS_JSON", None)
    ds_mean = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_MEAN", "[0.485, 0.456, 0.406]"))
    ds_std = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_STD", "[0.229, 0.224, 0.225]"))
    input_height = int(os.getenv("KEYPT_DETECTION_IMG_INPUT_HEIGHT", IN_H))
    input_width = int(os.getenv("KEYPT_DETECTION_IMG_INPUT_WIDTH", IN_W))
    batch_size = int(os.getenv("KEYPT_DETECTION_BATCH_SIZE", 8))
    sigma = int(os.getenv("KEYPT_GAUSSIAN_RADIUS_SIGMA", 2))
    
    # Load the maps and annotation dictionaries
    idx_to_class, idx_to_keypts = generate_class_keypoints_from_json(class_keypts_file)
    val_anno_dict = _get_dataset_specific_annotation(id, val_anno_dir)
    input_size = (input_height, input_width)
    flip_id_pairs = _get_dataset_specific_flip_pairs(id)

    # Load the model in evaluation mode
    model = kphrnet.get_trained_model(model_path, num_keypoints=len(idx_to_keypts))
    if not model:
        raise ValueError(f"Model type {model_type} is not supported for inference.")

    val_transforms = V2T.Compose([
                V2T.ToDtype(torch.float32, scale=True),
                V2T.Normalize(mean=ds_mean, std=ds_std)
            ])

    val_dataset = HRnetKeypointDetectionDataset(val_img_dir, 
                                            val_anno_dict,
                                            ds_mean,
                                            ds_std,
                                            val_transforms,
                                            idx_to_class,
                                            idx_to_keypts,
                                            input_size,
                                            flip_id_pairs,
                                            sigma,
                                            False) 
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    kphrnet.evaluate_per_keypoint_errors(model, val_loader, index_to_keypoints=idx_to_keypts)


def run_keypt_detection_inference(model_path, images_folder, idx_keypoints_json, model_type="hrnet_w32", save=True):
    """
    Runs inference with the given model on all the images in the provided folder.
    Args:
        model_path (str): Path to the trained model checkpoint.
        images_folder (str): Path to the folder containing images for inference.
        idx_keypoints_json (str): Path to the JSON file mapping keypoint indices to names.
        model_type (str): Type of the model. Default is "hrnet_w32".
    """
    print(f"\n-- Running inference with {model_type}\nModel:{model_path}\nImages:{images_folder}\nKeypoints JSON:{idx_keypoints_json}")
    if model_type not in supported_models:
        raise ValueError(f"Unsupported model type: {model_type}. Supported models are: {supported_models}")

    _, id_to_keypoints = generate_class_keypoints_from_json(idx_keypoints_json)
    
    print(f"\n-- Loaded keypoint mapping: {id_to_keypoints}")
     # Load the model in evaluation mode
    model = kphrnet.get_trained_model(model_path, num_keypoints=len(id_to_keypoints))

    if not model:
        raise ValueError(f"Model type {model_type} is not supported for inference.")
    
    if save:
        output_folder = os.path.join(images_folder, INFERENCE_OUTPUT_FOLDER)
        output_csv_path = os.path.join(output_folder, INFERENCE_OUTPUT_FILE)
        os.makedirs(output_folder, exist_ok=True)
        print(f"\n-- Inference output will be saved to: {output_folder}")

    ds_mean = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_MEAN", "[0.485, 0.456, 0.406]"))
    ds_std = ast.literal_eval(os.getenv("KEYPT_DETECTION_DATASET_STD", "[0.229, 0.224, 0.225]"))
    input_size = (int(os.getenv("KEYPT_DETECTION_IMG_INPUT_HEIGHT", IN_H)), int(os.getenv("KEYPT_DETECTION_IMG_INPUT_WIDTH", IN_W)))
    model.eval()
    image_paths = [os.path.join(images_folder, file) for file in os.listdir(images_folder) if file.lower().endswith(image_extensions)]
    inferences_times = []
    for file_path in image_paths:
        print(f"\n-- Processing image: {file_path}")
        pil_img = Image.open(file_path).convert("RGB")
        if model_type == "hrnet_w32":
            pil_img, inf_time = kphrnet.infer_on_image(model, pil_img, id_to_keypoints, ds_mean, ds_std, input_size)
            inferences_times.append(inf_time)
        
            if save:
                output_path = os.path.join(output_folder, os.path.basename(file_path))
                pil_img.save(output_path)
                values = {FILE: [file_path], INFERENCE_TIME: [inf_time]}
                write_to_csv(values, output_csv_path)
                print(f"Saved annotated image to: {output_path}")
            else:
                pil_img.show() 
    print(f"Inference times: {inferences_times}")
        
def main():
    parser = argparse.ArgumentParser(description="Run keypoint detector training or inference.")
    parser.add_argument(
        "-train",
        "--train",
        dest="train",
        action="store_true",
        default=True,
        help="Run training (default behavior).",
    )
    parser.add_argument(
        "-infer",
        "--infer",
        dest="infer",
        action="store_true",
        help="Run inference using a model and image path.",
    )

    parser.add_argument(
        "-evaluate_perpoint",
        "--evaluate_perpoint",
        dest="evaluate_perpoint",
        action="store_true",
        help="Evaluate per keypoint errors using a model and the default validation dataset."
    )

    parser.add_argument("--model_path", type=str, help="Path to the trained model checkpoint.")
    parser.add_argument("--image_path", type=str, help="Path to the input image for inference.")
    parser.add_argument("--idx_kpt_json", type=str, help="Path to the JSON file mapping keypoint indices to names.")
    args = parser.parse_args()

    if args.infer:
        if not args.model_path or not args.image_path or not args.idx_kpt_json:
            parser.error("--infer requires all of --model_path, --image_path, and --idx_kpt_json")
        run_keypt_detection_inference(args.model_path, args.image_path, args.idx_kpt_json)
    elif args.evaluate_perpoint:
        if not args.model_path:
            parser.error("--evaluate_perpoint requires --model_path")
        evaluate_per_keypoint_errors(args.model_path)
    elif args.train:
        run_keypt_detection_training()

if __name__ == "__main__":
    main()
