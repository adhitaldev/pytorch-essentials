"""
Modifies the HRNetW32 image classifier while still using the backbone to train with semantic keypoints.
In HRNetW32, every modules downstream of 'incre_modules' make up the complete Image Classification Head
in the official HRNet documentation.
Original paper: "Deep High-Resolution Represetntaion Learning for Human Pose Estimation" (Sun, et. all)
"""

from xml.parsers.expat import model
from matplotlib.pyplot import step
from matplotlib.pyplot import step
import numpy as np
import os
import random
import timeit
import torch
import tqdm
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import v2 as V2T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
from PIL import Image
from torch_vision.vision_utils import annotate_key_points_on_image, get_pil_image_from_torch_tensor, denormalize_image_tensor, gridify_multiple_tensor_images

class HRNetCustomPoseEstimator(nn.Module):
  def __init__(self, backbone, num_keypoints=9, freeze_backbone=True):
    super().__init__()
    self.backbone = backbone
    if freeze_backbone:
      for param in self.backbone.parameters():
        param.requires_grad = False

    # 1x1 Conv mapping 32 channels to num_keypoints
    self.keypoint_head = nn.Conv2d(
        in_channels=32,
        out_channels=num_keypoints,
        kernel_size=1,
        stride=1,
        padding=0,
    )

  def forward(self, x):
    # 1. Stem
    x = self.backbone.conv1(x)
    x = self.backbone.bn1(x)
    x = self.backbone.act1(x)
    x = self.backbone.conv2(x)
    x = self.backbone.bn2(x)
    x = self.backbone.act2(x)

    # 2. Stage 1 (layer1)
    x = self.backbone.layer1(x)

    # 3. Pass through Stage 2, 3, and 4 using timm's internal stage handlers
    # If using timm's HighResolutionNet, stages/transitions run cleanly sequentially:
    xl = [x]
    if hasattr(self.backbone, 'stage1'):
      xl = self.backbone.stage1(xl)

    # Transition 1 -> Stage 2
    x_list = []
    for i in range(2):
      if self.backbone.transition1[i] is not None:
        x_list.append(self.backbone.transition1[i](x))
      else:
        x_list.append(x)
    yl = self.backbone.stage2(x_list)

    # Transition 2 -> Stage 3
    x_list = []
    for i in range(len(self.backbone.transition2)):
      if self.backbone.transition2[i] is not None:
        # Check index mapping for downsampling branch
        if i < len(yl):
          x_list.append(self.backbone.transition2[i](yl[i]))
        else:
          x_list.append(self.backbone.transition2[i](yl[-1]))
      else:
        x_list.append(yl[i])
    yl = self.backbone.stage3(x_list)

    # Transition 3 -> Stage 4
    x_list = []
    for i in range(len(self.backbone.transition3)):
      if self.backbone.transition3[i] is not None:
        if i < len(yl):
          x_list.append(self.backbone.transition3[i](yl[i]))
        else:
          x_list.append(self.backbone.transition3[i](yl[-1]))
      else:
        x_list.append(yl[i])
    yl = self.backbone.stage4(x_list)

    # yl[0] holds Stage 4 Branch 0 features: shape (Batch, 32, 64, 48)
    high_res_features = yl[0]

    # Map to keypoint heatmaps: shape (Batch, 9, 64, 48)
    return self.keypoint_head(high_res_features)
 
import torch


@torch.no_grad()
def decode_heatmaps(heatmaps, img_size=(256, 192), subpixel=True):
  """
    Extracts continuous (x, y) coordinates and peak confidences from heatmap tensors.
    
    Args:
        heatmaps: Tensor of shape (B, K, H_map, W_map) or (K, H_map, W_map)
        img_size: Tuple (target_h, target_w)
        subpixel: Whether to apply continuous parabolic peak refinement
        
    Returns:
        keypoints:  NumPy array of shape (B, K, 2) [or (K, 2) if input was 3D]
        confidence: NumPy array of shape (B, K)    [or (K,) if input was 3D]
    """
  was_3d = heatmaps.dim() == 3
  if was_3d:
    heatmaps = heatmaps.unsqueeze(0)

  batch_size, num_keypoints, h_map, w_map = heatmaps.shape
  target_h, target_w = img_size
  stride_x = target_w / w_map
  stride_y = target_h / h_map

  # 1. Flatten and find peak index & confidence
  heatmaps_reshaped = heatmaps.reshape(batch_size, num_keypoints, -1)
  maxvals, idx = torch.max(heatmaps_reshaped, dim=2)  # [B, K]

  px = (idx % w_map).long()  # [B, K]
  py = (idx // w_map).long()  # [B, K]

  shift_x = torch.zeros_like(maxvals)
  shift_y = torch.zeros_like(maxvals)

  # 2. Vectorized continuous sub-pixel refinement
  if subpixel:
    px_plus = torch.clamp(px + 1, max=w_map - 1)
    px_minus = torch.clamp(px - 1, min=0)
    py_plus = torch.clamp(py + 1, max=h_map - 1)
    py_minus = torch.clamp(py - 1, min=0)

    b_idx = (
        torch.arange(batch_size, device=heatmaps.device)
        .view(batch_size, 1)
        .expand(batch_size, num_keypoints)
    )
    k_idx = (
        torch.arange(num_keypoints, device=heatmaps.device)
        .view(1, num_keypoints)
        .expand(batch_size, num_keypoints)
    )

    dx = (
        heatmaps[b_idx, k_idx, py, px_plus]
        - heatmaps[b_idx, k_idx, py, px_minus]
    )
    dy = (
        heatmaps[b_idx, k_idx, py_plus, px]
        - heatmaps[b_idx, k_idx, py_minus, px]
    )

    valid_interior = (px > 0) & (px < w_map - 1) & (py > 0) & (py < h_map - 1)
    shift_x[valid_interior] = torch.clamp(dx[valid_interior] * 0.25, -0.5, 0.5)
    shift_y[valid_interior] = torch.clamp(dy[valid_interior] * 0.25, -0.5, 0.5)

  # 3. Map continuous heatmap coordinates to image pixel space
  preds = torch.zeros((batch_size, num_keypoints, 2), device=heatmaps.device)
  preds[:, :, 0] = (px.float() + shift_x) * stride_x
  preds[:, :, 1] = (py.float() + shift_y) * stride_y

  keypoints = preds.cpu().numpy()
  confidence = maxvals.cpu().numpy()

  if was_3d:
    return keypoints[0], confidence[0]
  return keypoints, confidence

def get_model_backbone(only_features=True):
    model = timm.create_model("hrnet_w32", pretrained=True, f_only=only_features)
    print(f"Loaded HRNetW32 model with only_features={only_features}. Model architecture:\n{model}")
    return model

def modify_model_get_backbone(model):
    """
    Modifies the HRNet classifier to output 'n' landmark points.
    """
    # Change the modules inside the classifier head to identity
    # so feature maps pass through it intact
    model.incre_modules = torch.nn.Identity()
    model.downsamp_modules = torch.nn.Identity()
    model.final_layer = torch.nn.Identity()
    model.global_pool = torch.nn.Identity()
    model.head_drop = torch.nn.Identity()
    model.classifier = torch.nn.Identity()
    return model

@torch.no_grad()
def create_groundtruth_prediction_comparison(
    model,
    device,
    val_dataset,
    image_indexes,
    epoch,
    id_to_keypts,
    ds_mean,
    ds_std,
    input_size,
    score_threshold=0.0,
    artifacts_path=None,
):
  """
    Creates and returns a grid of side-by-side image comparisons of ground-truth keypoints
    with predicted keypoints.
    """
  if not val_dataset or not image_indexes:
    print(
        f"{create_groundtruth_prediction_comparison.__name__}: No dataset"
        " and/or images provided"
    )
    return

  input_height, input_width = input_size
  img_tensors = []
  model.eval()
  print(f"Creating comparison visualization for epoch {epoch}...")

  for sample_idx in image_indexes:
    image, target_heatmaps, target_mask, class_id = val_dataset[sample_idx]

    # --- 1. Ground Truth Image & Keypoints ---
    # Pass 3D target_heatmaps [K, H, W] so decode_heatmaps returns (K, 2) and (K,) directly
    gt_kpts, gt_confs = decode_heatmaps(
        target_heatmaps, img_size=(input_height, input_width)
    )

    adjusted_gt_kpts, valid_gt_confs, valid_gt_names = [], [], []
    for k_idx, kp in enumerate(gt_kpts):
      if target_mask[k_idx].item() == 0 or gt_confs[k_idx] <= 0:
        continue
      adjusted_gt_kpts.append((float(kp[0]), float(kp[1])))
      valid_gt_confs.append(float(gt_confs[k_idx]))
      valid_gt_names.append(id_to_keypts[k_idx])

    denorm_img = denormalize_image_tensor(image, ds_mean, ds_std)
    gt_pil = get_pil_image_from_torch_tensor(denorm_img)
    gt_pil = annotate_key_points_on_image(
        gt_pil,
        keypoints=adjusted_gt_kpts,
        names=valid_gt_names,
        confidences=valid_gt_confs,
        output_path=None,
        show=False,
    )
    img_tensors.append(TF.to_tensor(gt_pil))

    # --- 2. Predicted Image & Keypoints ---
    pred_heatmaps = model(image.unsqueeze(0).to(device))
    # Index [0] on 4D output [1, K, H, W] -> [K, H, W] so decode_heatmaps returns (K, 2)
    pred_kpts, pred_confs = decode_heatmaps(
        pred_heatmaps[0], img_size=(input_height, input_width)
    )

    adjusted_pred_kpts, valid_pred_confs, valid_pred_names = [], [], []
    for k_idx, kp in enumerate(pred_kpts):
      if pred_confs[k_idx] < score_threshold:
        continue
      adjusted_pred_kpts.append((float(kp[0]), float(kp[1])))
      valid_pred_confs.append(float(pred_confs[k_idx]))
      valid_pred_names.append(id_to_keypts[k_idx])

    pred_pil = get_pil_image_from_torch_tensor(denorm_img)
    pred_pil = annotate_key_points_on_image(
        pred_pil,
        keypoints=adjusted_pred_kpts,
        names=valid_pred_names,
        confidences=valid_pred_confs,
        output_path=None,
        show=False,
    )
    img_tensors.append(TF.to_tensor(pred_pil))

  img_grid = gridify_multiple_tensor_images(
      img_tensors,
      title=f"After Epoch {epoch}",
      cols=2,
      cell_size=(input_width * 2, input_height * 2),
  )

  if artifacts_path and os.path.exists(artifacts_path):
    output = os.path.join(artifacts_path, f"epoch_{epoch}.jpg")
    img_grid.save(output)

  return img_grid

def create_random_keypts_dataset_images(dataset,
                                        id_to_keypts,
                                        ds_mean,
                                        ds_std,
                                        input_size,
                                        num_images=0,
                                        title="",
                                        padding=10,
                                        class_colors=["blue", "red", "green"],
                                        artifacts_path=None):
  """
  Creates and returns a grid of 'num_images' random images from the given 'dataset'
  and adds a title and padding if requested. Saves it if necessary.
  """
  if not dataset:
      print(f"{create_random_keypts_dataset_images.__name__} No dataset provided to draw samples")
      return

  if  num_images <= 0:
      print(f"{create_random_keypts_dataset_images.__name__} Number of images to draw <= 0")
      return

  indexes = [random.randint(0, len(dataset) - 1) for _ in range(num_images)]
  img_tensors = []

  for idx in indexes:
      image, heatmaps, target_mask, class_id = dataset[idx]
      keypts, confidences = decode_heatmaps(heatmaps, input_size)
      # Drawing the image back with keypoints
      adjusted_kpts = []
      confs = []
      names = []
      for idx, kp in enumerate(keypts):
        if confidences[idx] <= 0:
          continue
        x = kp[0]
        y = kp[1]
        adjusted_kpts.append((x, y))
        confs.append(confidences[idx])
        names.append(id_to_keypts[idx])
      denorm_img = denormalize_image_tensor(image, ds_mean, ds_std)
      pil_img = get_pil_image_from_torch_tensor(denorm_img)
      pil_img = annotate_key_points_on_image(pil_img, keypoints=adjusted_kpts, names=names,  confidences=confs, output_path=None, show=False)
      #pil_img.show()
      
      img_tensors.append(TF.to_tensor(pil_img))
  img_grid = gridify_multiple_tensor_images(img_tensors, title=title)
  # save if artifacts path is provided
  if os.path.exists(artifacts_path):
      img_name = f"{title}.jpg"
      output = os.path.join(artifacts_path, img_name)
      img_grid.save(output)
  return img_grid

@torch.no_grad()
def infer_on_image(
    model,
    pil_img,
    id_to_keypoints,
    ds_mean,
    ds_std,
    input_size,
    score_threshold=0.0,
):
  """
    Infers on a PIL image with the given model and returns the annotated PIL image and inference time.
    """
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model.eval()
  model = model.to(device)

  pil_img = pil_img.convert("RGB")
  input_height, input_width = input_size
  image_resized = pil_img.resize((input_width, input_height), Image.BILINEAR)

  transform = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize(mean=ds_mean, std=ds_std),
  ])
  image_tensor = transform(image_resized).unsqueeze(0).to(device)

  if device == "cuda":
    torch.cuda.synchronize()
  begin = timeit.default_timer()

  pred_heatmaps = model(image_tensor)

  if device == "cuda":
    torch.cuda.synchronize()
  end = timeit.default_timer()

  # Pass 3D [K, H, W] slice so decode_heatmaps returns (K, 2) and (K,) directly
  keypts, confidences = decode_heatmaps(pred_heatmaps[0], input_size)

  adjusted_kpts = []
  confs = []
  names = []
  for k_idx, kp in enumerate(keypts):
    if confidences[k_idx] < score_threshold:
      continue
    x, y = float(kp[0]), float(kp[1])
    adjusted_kpts.append((x, y))
    confs.append(float(confidences[k_idx]))
    names.append(id_to_keypoints[k_idx])

  # Reuse image_resized directly (no need to denormalize a GPU tensor)
  annotated_img = annotate_key_points_on_image(
      image_resized.copy(),
      keypoints=adjusted_kpts,
      names=names,
      confidences=confs,
      output_path=None,
      show=False,
  )
  inf_time = end - begin
  return annotated_img, inf_time

@torch.no_grad()
def evaluate_per_keypoint_errors(model,
                                 val_loader,
                                 pck_thresh=16.0,
                                 index_to_keypoints=None):
  if not index_to_keypoints:
    print("Unable to evaluate per keypoint errors without index_to_keypoints mapping provided. Using default names.")
    return
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model.eval()
  num_keypoints = len(index_to_keypoints)

  # GPU accumulators per keypoint channel [K]
  kpt_dist_sum = torch.zeros(
      num_keypoints, device=device, dtype=torch.float64
  )
  kpt_correct_pck = torch.zeros(
      num_keypoints, device=device, dtype=torch.float64
  )
  kpt_valid_count = torch.zeros(
      num_keypoints, device=device, dtype=torch.float64
  )

  # Store all valid distances per channel for median & 90th percentile (outlier) calculation
  channel_errors = [[] for _ in range(num_keypoints)]

  for images, target_heatmaps, target_mask, _ in tqdm.tqdm(
      val_loader, desc="Inspecting Keypoints"
  ):
    images = images.to(device, non_blocking=True)
    target_heatmaps = target_heatmaps.to(device, non_blocking=True)
    target_mask = target_mask.to(device, non_blocking=True)

    raw_heatmaps = model(images)
    b, k, h_hm, w_hm = raw_heatmaps.shape

    pred_flat = raw_heatmaps.reshape(b, k, -1)
    targ_flat = target_heatmaps.reshape(b, k, -1)

    _, pred_idx = torch.max(pred_flat, dim=2)
    _, targ_idx = torch.max(targ_flat, dim=2)

    px = (pred_idx % w_hm).long()
    py = (pred_idx // w_hm).long()
    targ_x = (targ_idx % w_hm).float() * 4.0
    targ_y = (targ_idx // w_hm).float() * 4.0

    # Vectorized continuous sub-pixel refinement
    px_plus = torch.clamp(px + 1, max=w_hm - 1)
    px_minus = torch.clamp(px - 1, min=0)
    py_plus = torch.clamp(py + 1, max=h_hm - 1)
    py_minus = torch.clamp(py - 1, min=0)

    b_idx = torch.arange(b, device=device).view(b, 1).expand(b, k)
    k_idx = torch.arange(k, device=device).view(1, k).expand(b, k)

    dx = (
        raw_heatmaps[b_idx, k_idx, py, px_plus]
        - raw_heatmaps[b_idx, k_idx, py, px_minus]
    )
    dy = (
        raw_heatmaps[b_idx, k_idx, py_plus, px]
        - raw_heatmaps[b_idx, k_idx, py_minus, px]
    )

    valid_interior = (px > 0) & (px < w_hm - 1) & (py > 0) & (py < h_hm - 1)
    shift_x = torch.zeros_like(dx)
    shift_y = torch.zeros_like(dy)

    shift_x[valid_interior] = (
        torch.clamp(dx[valid_interior] * 0.25, -0.5, 0.5) * 4.0
    )
    shift_y[valid_interior] = (
        torch.clamp(dy[valid_interior] * 0.25, -0.5, 0.5) * 4.0
    )
    pred_x = (px.float() * 4.0) + shift_x
    pred_y = (py.float() * 4.0) + shift_y

    euclidean_dist = torch.sqrt(
        (pred_x - targ_x) ** 2 + (pred_y - targ_y) ** 2
    )  # [B, K]
    is_visible = target_mask.squeeze(-1) > 0  # [B, K]

    # Accumulate per-channel totals
    valid_dists = torch.where(
        is_visible, euclidean_dist, torch.zeros_like(euclidean_dist)
    )
    kpt_dist_sum += valid_dists.sum(dim=0)
    kpt_correct_pck += ((euclidean_dist <= pck_thresh) & is_visible).sum(dim=0)
    kpt_valid_count += is_visible.sum(dim=0)

    # Collect per-channel arrays for median/P90 diagnostics
    dist_cpu = euclidean_dist.cpu().numpy()
    vis_cpu = is_visible.cpu().numpy()
    for ki in range(k):
      valid_k = dist_cpu[vis_cpu[:, ki], ki]
      if len(valid_k) > 0:
        channel_errors[ki].extend(valid_k.tolist())

  # Build summary DataFrame
  rows = []
  for ki in range(num_keypoints):
    errs = np.array(channel_errors[ki])
    count = int(kpt_valid_count[ki].item())
    mean_err = (kpt_dist_sum[ki] / max(count, 1)).item()
    pck = (kpt_correct_pck[ki] / max(count, 1)).item() * 100.0
    med_err = float(np.median(errs)) if len(errs) > 0 else 0.0
    p90_err = float(np.percentile(errs, 90)) if len(errs) > 0 else 0.0

    rows.append({
        "Channel": ki,
        "Keypoint": (
            index_to_keypoints[ki] if ki < len(index_to_keypoints) else f"Kpt_{ki}"
        ),
        "Visible_Count": count,
        "Mean_PX_Error": round(mean_err, 2),
        "Median_PX_Error": round(med_err, 2),
        "P90_PX_Error": round(p90_err, 2),
        "PCK@0.05 (%)": round(pck, 1),
    })

  report_df = pd.DataFrame(rows).sort_values(
      by="Mean_PX_Error", ascending=False
  )
  print(report_df.to_string(index=False))
  report_df.to_csv("per_keypoint_errors.csv", index=False)
  return report_df

def get_trained_model(model_path, num_keypoints=9):
  model = get_model_backbone(False)
  model = modify_model_get_backbone(model)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model = HRNetCustomPoseEstimator(backbone=model, num_keypoints=num_keypoints)
  checkpoint = torch.load(model_path, map_location=device, weights_only=True)

  # 3. Handle checkpoints saved either as raw state_dict or as a wrapper dict
  if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
  elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
  else:
    state_dict = checkpoint  # The checkpoint is the raw OrderedDict
  # 4. Load weights into the model
  model.load_state_dict(state_dict)
  return model.to(device)

if __name__ == "__main__":
  print(f"Use the key_pt_det_script.py to use and train with this model")