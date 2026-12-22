"""
Class that encapsulates the logic of running the HRNet32 pose estimation model
by taking in the config, setting up the data, running the training, and then
evaluating it.
"""
import math
import numpy as np
import random
import timm
import tqdm
import torch
import torch.nn as nn
from torchvision.transforms import v2 as V2T
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_vision.keypt_config import KeyPtConfig
from torch_vision.keypt_hrnet_w32 import HRNetCustomPoseEstimator, create_random_keypts_dataset_images, create_groundtruth_prediction_comparison
from torch_vision.keypt_hrnet_dataset import HRnetKeypointDetectionDataset
from torch_vision.keypt_utils import create_keypts_output_infrastructure, generate_final_analytics, load_keypts_env, EPOCH, STEP, LR, LOSS, TRAIN_LOSS, VALIDATION_LOSS, MEAN_PIXEL_ERROR, MEDIAN_PIXEL_ERROR,PRECISION, RECALL, F1_SCORE
from utils.model_utils import write_to_csv, read_from_csv

class HrNet32KeyPtDetectionRunner:
    def __init__(self, config: KeyPtConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.steps = 0
        print(f"Training Configuration: {self.config}")
        print(f"Using device: {self.device}")

    def run_keydet_training(self):
        model = self._get_model_backbone(False)
        model = self._modify_model_get_backbone(model)
        model = HRNetCustomPoseEstimator(backbone=model, num_keypoints=len(self.config.idx_to_keypts), freeze_backbone=False)
        print(f"Model Summary: {model}")
        train_loader, val_loader = self._get_key_pts_data_loaders()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        optimizer = torch.optim.AdamW(
              [
                  {"params": model.backbone.parameters(), "lr": 1e-4},
                  {"params": model.keypoint_head.parameters(), "lr": 1e-3},
              ],
              weight_decay=1e-4,
          )
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=self.config.epochs, eta_min=1e-6)
        loss_func = nn.MSELoss(reduction="none") # 'none' enables manual visibility masking
        if self.config.quick_test_iterations <= 0:
            self._start_training_validation(model, device, optimizer, lr_scheduler, loss_func, train_loader, val_loader)
        else:
            self._run_quick_train_test(model, device, loss_func, train_loader, optimizer )

    def _start_training_validation(self, model, device, optimizer,lr_scheduler, loss_func, train_loader, val_loader):
        model_name = model.__class__.__name__
        print(f"""
                Model: {model_name}
                Total Training Images: {len(train_loader.dataset)}
                Total Validation Images: {len(val_loader.dataset)}
                Optimizer: {optimizer}
                """)
        
        # Setting up the path for output and analytics and convert ids to names
        model_path, artifacts_path, analytics_path, epoch_results_path = create_keypts_output_infrastructure(self.config.output_path, self.config.training_id , model_name)
    
        # Display samples of dataset images 
        if self.config.num_display_samples > 0:
            train_imgs = create_random_keypts_dataset_images(train_loader.dataset, self.config.idx_to_keypts,ds_mean=self.config.ds_mean, ds_std=self.config.ds_std,input_size=self.config.input_size, num_images=self.config.num_display_samples, title=f"{model_name}_{self.config.num_display_samples}_Training_Samples", artifacts_path=artifacts_path)
            val_imgs = create_random_keypts_dataset_images(val_loader.dataset, self.config.idx_to_keypts, ds_mean=self.config.ds_mean, ds_std=self.config.ds_std, input_size=self.config.input_size, num_images=self.config.num_display_samples, title=f"{model_name}_{self.config.num_display_samples}_Validation_Samples", artifacts_path=artifacts_path)
            train_imgs.show()
            val_imgs.show()
        
        # comparison_indexes = None
        if self.config.num_comparison_imgs > 0:
            comparison_indexes = [random.randint(0, len(val_loader.dataset) - 1) for _ in range(self.config.num_comparison_imgs)]
        
        # Training and validation through epochs
        model = model.to(device)
        self.steps = 0
        best_median_px_error = math.inf 
        best_validation_loss = math.inf
        for epoch in range(self.config.epochs):
            avg_train_loss = self._train_one_epoch(
                                            model,
                                            train_loader,
                                            device,
                                            optimizer,
                                            loss_func,
                                            epoch,
                                            analytics_path)

            eval_result = self._evaluate_one_epoch_with_pr(
                                                    model,
                                                    val_loader, 
                                                    device,
                                                    loss_func,
                                                     epoch
                                                    )
        
            # Update the learning rate scheduler after each epoch
            lr_scheduler.step()  
        
            # Append train loss to the eval_result  and change to create a dataframe for output
            res = {
              EPOCH: [epoch + 1],
              TRAIN_LOSS: [avg_train_loss],
              VALIDATION_LOSS: [eval_result[VALIDATION_LOSS]],
              MEAN_PIXEL_ERROR: [eval_result[MEAN_PIXEL_ERROR]],
              MEDIAN_PIXEL_ERROR: [eval_result[MEDIAN_PIXEL_ERROR]],
              PRECISION: [eval_result[PRECISION]],
              RECALL: [eval_result[RECALL]],
              F1_SCORE: [eval_result[F1_SCORE]],
              LR: [lr_scheduler.get_last_lr()[0]]
            }
            
            print(res)
            if analytics_path:
              write_to_csv(res, epoch_results_path)
        
            # Save the best model for least pixel error and least validation loss
            curr_median_pixel_error = eval_result[MEDIAN_PIXEL_ERROR]
            curr_validation_loss = eval_result[VALIDATION_LOSS]
            if curr_median_pixel_error < best_median_px_error and curr_validation_loss < best_validation_loss:
                best_median_px_error = curr_median_pixel_error
                best_validation_loss = curr_validation_loss
                print(f"Updating best median pixel error: {best_median_px_error} validation loss: {best_validation_loss} and saving model")
                torch.save(model.state_dict(), model_path)
            
            if self.config.num_comparison_imgs > 0:
                comp_img = create_groundtruth_prediction_comparison(model, 
                                                                    device,
                                                                    val_loader.dataset,
                                                                    comparison_indexes,
                                                                    epoch + 1,
                                                                    self.config.idx_to_keypts,
                                                                    ds_mean=self.config.ds_mean,
                                                                    ds_std=self.config.ds_std,
                                                                    input_size=self.config.input_size,
                                                                    score_threshold=self.config.score_threshold,
                                                                    artifacts_path=artifacts_path)  
                comp_img.show()
            
        generate_final_analytics(analytics_path, epoch_results_path, artifacts_path)
        
        print("\n--------------- TRAINING & VALIDATION COMPLETE ----------------")

    def _train_one_epoch(self, model, train_loader, device, optimizer, loss_func, curr_epoch, analytics_path):
        """
        Trains a single epoch of the HRnet pose estimator
        """
        model.train()
        running_train_loss = 0
        images_so_far = 0
        pbar = pbar = tqdm.tqdm(train_loader, desc=f"Epoch {curr_epoch + 1}/{self.config.epochs} [Train]")
        for idx,(images, target_heatmaps, target_mask, class_id) in enumerate(pbar, start=1):
            images = images.to(device) # required shape (batch_size, 3, 256, 192)
            target_heatmaps = target_heatmaps.to(device) # required shape (batch_size, num_keypts, 64, 48)
            target_mask = target_mask.to(device) # required shape (batch_size, num_keypts, 1)
            optimizer.zero_grad()
            pred_heatmaps = model(images)# required shape (batch_size, num_keypts, 64, 48) i.e. same as target_heatmaps

            # Raw element wise squared differences [batch_size, num_keypts, 64, 48]
            raw_loss = loss_func(pred_heatmaps, target_heatmaps)

            # Average spatial dimension loss
            avg_kpt_loss = raw_loss.mean(dim=[2, 3])

            # Visibility mask 
            masked_loss = avg_kpt_loss * target_mask.squeeze(-1)
            valid_keypoints = torch.clamp(target_mask.sum(), min=1.0) # avoid div by zero if there are no valid key_pts
            loss = 0.5 * (masked_loss.sum() / valid_keypoints)

            # Backward pass & parameter optimization
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Running loss 
            running_train_loss += loss.item()
            images_so_far += len(images)
            curr_avg_loss = running_train_loss / idx
            self.steps += 1
            pbar.set_postfix(steps=f"{self.steps}", images=f"{images_so_far} / {len(train_loader.dataset)}", avg_loss=f"{curr_avg_loss:.4f}")

            # Save the analytics on a 'step' level
            result = {
                EPOCH: [curr_epoch + 1],
                STEP: [self.steps],
                LR: optimizer.param_groups[0]['lr'],
                LOSS: [curr_avg_loss]
            }
            print(result)
            if analytics_path:
                write_to_csv(result, analytics_path)
        avg_training_loss = running_train_loss / len(train_loader)
        return avg_training_loss

    def _evaluate_one_epoch_with_pr(self, model, val_loader, device, loss_func, curr_epoch):
        """Evaluates validation loss, pixel errors, and Precision/Recall/F1 score."""
        model.eval()
        pbar = tqdm.tqdm(
            val_loader, desc=f"Epoch {curr_epoch + 1}/{self.config.epochs} [Validate]"
        )

        total_val_loss = 0.0
        total_valid_keypoints = 0.0
        total_pixel_distance_error = 0.0
        pixel_errors = []
        
        total_tp = 0
        total_fp = 0
        total_fn = 0
    
        with torch.no_grad():
            for images, target_heatmaps, target_mask, class_id in pbar:
                images = images.to(device, non_blocking=True)
                target_heatmaps = target_heatmaps.to(device, non_blocking=True)
                target_mask = target_mask.to(device, non_blocking=True)

                # 1. Forward Pass (Linear outputs matching MSE training)
                raw_heatmaps = model(images)  # [B, K, H, W]
                b, k, h_hm, w_hm = raw_heatmaps.shape

                # 2. Masked MSE Loss
                raw_loss = loss_func(raw_heatmaps, target_heatmaps)
                avg_kpt_loss = raw_loss.mean(dim=[2, 3])
                masked_loss = avg_kpt_loss * target_mask.squeeze(-1)

                batch_valid_kpts = target_mask.sum().item()
                total_val_loss += 0.5 * masked_loss.sum().item()
                total_valid_keypoints += batch_valid_kpts

                # 3. Peak Finding
                pred_flat = raw_heatmaps.reshape(b, k, -1)
                targ_flat = target_heatmaps.reshape(b, k, -1)

                pred_confs, pred_idx = torch.max(pred_flat, dim=2)  # [B, K]
                _, targ_idx = torch.max(targ_flat, dim=2)  # [B, K]

                px = (pred_idx % w_hm).long()  # [B, K]
                py = (pred_idx // w_hm).long()  # [B, K]

                targ_x = (targ_idx % w_hm).float() * 4.0
                targ_y = (targ_idx // w_hm).float() * 4.0

                # 4. Vectorized Continuous Sub-Pixel Refinement (Zero GPU stalls)
                px_plus = torch.clamp(px + 1, max=w_hm - 1)
                px_minus = torch.clamp(px - 1, min=0)
                py_plus = torch.clamp(py + 1, max=h_hm - 1)
                py_minus = torch.clamp(py - 1, min=0)

                b_idx = torch.arange(b, device=device).view(b, 1).expand(b, k)
                k_idx = torch.arange(k, device=device).view(1, k).expand(b, k)

                # Gather central neighbors directly on GPU
                dx = (
                    raw_heatmaps[b_idx, k_idx, py, px_plus]
                    - raw_heatmaps[b_idx, k_idx, py, px_minus]
                )
                dy = (
                    raw_heatmaps[b_idx, k_idx, py_plus, px]
                    - raw_heatmaps[b_idx, k_idx, py_minus, px]
                )

                # Interior bounds mask (px in [1, W-2] and py in [1, H-2])
                valid_interior = (px > 0) & (px < w_hm - 1) & (py > 0) & (py < h_hm - 1)

                shift_x = torch.zeros_like(dx)
                shift_y = torch.zeros_like(dy)

                # Continuous parabolic interpolation bounded to [-0.5, 0.5] heatmap px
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
                )

                # 5. Metrics Accumulation
                is_gt_visible = target_mask.squeeze(-1) > 0  # [B, K]
                is_pred_positive = pred_confs >= self.config.score_threshold  # [B, K]
                is_within_dist = euclidean_dist <= self.config.dist_threshold  # [B, K]

                total_tp += (
                    (is_gt_visible & is_pred_positive & is_within_dist).sum().item()
                )
                total_fp += (
                    (is_pred_positive & (~is_gt_visible | ~is_within_dist)).sum().item()
                )
                total_fn += (
                    (is_gt_visible & (~is_pred_positive | ~is_within_dist)).sum().item()
                )

                if is_gt_visible.any():
                    valid_errs = euclidean_dist[is_gt_visible].cpu().numpy()
                    total_pixel_distance_error += valid_errs.sum()
                    pixel_errors.extend(valid_errs.tolist())
    
        # 6. Reductions
        final_norm = max(total_valid_keypoints, 1.0)
        final_val_loss = total_val_loss / final_norm
        final_mean_pixel_err = total_pixel_distance_error / final_norm
        final_median_pixel_err = (
            float(np.median(pixel_errors)) if pixel_errors else 0.0
        )
    
        precision = (
            total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        )
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1_score = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
    
        return {
            EPOCH: curr_epoch + 1,
            VALIDATION_LOSS: final_val_loss,
            MEAN_PIXEL_ERROR: final_mean_pixel_err,
            MEDIAN_PIXEL_ERROR: final_median_pixel_err,
            PRECISION: precision,
            RECALL: recall,
            F1_SCORE: f1_score,
        }

    def _run_quick_train_test(self, model, device, loss_func,train_loader, optimizer):
        if self.config.quick_test_iterations <= 0:
            print(f"Invalid number of quick test iterations {self.config.quick_test_iterations}")
            return
        
        print(f"Starting a quick train test on a single batch for {self.config.quick_test_iterations} iterations to verify training loop...")
        # Extract exactly one batch
        images, target_heatmaps, target_mask, _ = next(iter(train_loader))
        images = images.to(device)
        target_heatmaps = target_heatmaps.to(device)
        target_mask = target_mask.to(device)

        model.train()
        # Run {num_iterations} iterations (steps) on this single batch
        for step in range(self.config.quick_test_iterations):
            optimizer.zero_grad()
            pred_heatmaps = model(images)

            raw_loss = loss_func(pred_heatmaps, target_heatmaps)
            avg_kpt_loss = raw_loss.mean(dim=[2, 3])
            masked_loss = avg_kpt_loss * target_mask.squeeze(-1)
            valid_keypoints = torch.clamp(target_mask.sum(), min=1.0)
            loss = 0.5 * (masked_loss.sum() / valid_keypoints)

            loss.backward()
            optimizer.step()

            if (step + 1) % 20 == 0:
                print(f"Iteration {step + 1}/{self.config.quick_test_iterations} - Loss: {loss.item():.6f}")

        # Quick evaluation of the same batch
        model.eval()
        with torch.no_grad():
            pred_heatmaps = model(images)  # [B, 24, 64, 48]

            # Decode peak coordinates
            b, k, h_hm, w_hm = pred_heatmaps.shape
            pred_flat = pred_heatmaps.reshape(b, k, -1)
            targ_flat = target_heatmaps.reshape(b, k, -1)

            _, pred_idx = torch.max(pred_flat, dim=2)
            _, targ_idx = torch.max(targ_flat, dim=2)

            pred_x = (pred_idx % w_hm).float() * 4.0
            pred_y = (pred_idx // w_hm).float() * 4.0
            targ_x = (targ_idx % w_hm).float() * 4.0
            targ_y = (targ_idx // w_hm).float() * 4.0

            dist = torch.sqrt((pred_x - targ_x) ** 2 + (pred_y - targ_y) ** 2)
            valid_mask = target_mask.squeeze(-1) > 0

            batch_mean_err = dist[valid_mask].mean().item()
            print(f"Batch Mean Pixel Error: {batch_mean_err:.2f} px")

    def _get_key_pts_data_loaders(self):
        print("\n--------------- PREPARING HRNET KEYPOINT DETECTOR DATA IN PROGRESS ----------------")
        train_transforms = self.config.train_transforms
        if not train_transforms:
            train_transforms =  V2T.Compose([
                V2T.RandomAffine(degrees=30, scale=(0.8, 1.2), fill=128),
                V2T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                V2T.ToDtype(torch.float32, scale=True),
                V2T.Normalize(mean=self.config.ds_mean, std=self.config.ds_std)
            ])

        # Validation transfroms (normalize only)
        val_transforms = self.config.val_transforms
        if not val_transforms:
            val_transforms = V2T.Compose([
                V2T.ToDtype(torch.float32, scale=True),
                V2T.Normalize(mean=self.config.ds_mean, std=self.config.ds_std)
            ])

        train_dataset = HRnetKeypointDetectionDataset(self.config.train_img_dir,
                                                    self.config.train_anno_map,
                                                    self.config.ds_mean,
                                                    self.config.ds_std,
                                                    train_transforms,
                                                    self.config.idx_to_classes,
                                                    self.config.idx_to_keypts,
                                                    self.config.input_size,
                                                    self.config.flip_idx_pairs,
                                                    self.config.sigma,
                                                    True)
        img_name = train_dataset.images[0]
        print("Raw kpts sample:", train_dataset.annotations_dict[img_name]["keypoints"][:9])
        img, hms, mask, _ = train_dataset[0]
        print("Active mask sum:", mask.sum().item(), "| Heatmap max per channel:", hms.amax(dim=(1, 2)).tolist())

        
        val_dataset = HRnetKeypointDetectionDataset(self.config.val_img_dir, 
                                            self.config.val_anno_map,
                                            self.config.ds_mean,
                                            self.config.ds_std,
                                            val_transforms,
                                            self.config.idx_to_classes,
                                            self.config.idx_to_keypts,
                                            self.config.input_size,
                                            self.config.flip_idx_pairs,
                                            self.config.sigma,
                                            False) 
        
        # Data loaders
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)
        return train_loader, val_loader

    def _get_model_backbone(self, only_features=True):
        model = timm.create_model("hrnet_w32", pretrained=True, f_only=only_features)
        #print(f"Loaded HRNetW32 model with only_features={only_features}. Model architecture:\n{model}")
        return model

    def _modify_model_get_backbone(self, model):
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

    