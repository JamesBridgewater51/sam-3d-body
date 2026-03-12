# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import List, Optional, Union

import cv2

import numpy as np
import torch

from sam_3d_body.data.transforms import (
    Compose,
    GetBBoxCenterScale,
    TopdownAffine,
    VisionTransformWrapper,
)

from sam_3d_body.data.utils.io import load_image
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to
from torchvision.transforms import ToTensor


class SAM3DBodyEstimator:
    def __init__(
        self,
        sam_3d_body_model,
        model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=None,
    ):
        self.device = sam_3d_body_model.device
        self.model, self.cfg = sam_3d_body_model, model_cfg
        self.detector = human_detector
        self.sam = human_segmentor
        self.fov_estimator = fov_estimator
        self.thresh_wrist_angle = 1.4

        # For mesh visualization
        self.faces = self.model.head_pose.faces.cpu().numpy()

        if self.detector is None:
            print("No human detector is used...")
        if self.sam is None:
            print("Mask-condition inference is not supported...")
        if self.fov_estimator is None:
            print("No FOV estimator... Using the default FOV!")

        self.transform = Compose(
            [
                GetBBoxCenterScale(),
                TopdownAffine(input_size=self.cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )
        self.transform_hand = Compose(
            [
                GetBBoxCenterScale(padding=0.9),
                TopdownAffine(input_size=self.cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )

    @torch.no_grad()
    def process_one_image(
        self,
        img: Union[str, np.ndarray],
        bboxes: Optional[np.ndarray] = None,
        masks: Optional[np.ndarray] = None,
        cam_int: Optional[np.ndarray] = None,
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "full",
    ):
        """
        Perform model prediction in top-down format: assuming input is a full image.

        Args:
            img: Input image (path or numpy array)
            bboxes: Optional pre-computed bounding boxes
            masks: Optional pre-computed masks (numpy array). If provided, SAM2 will be skipped.
            det_cat_id: Detection category ID
            bbox_thr: Bounding box threshold
            nms_thr: NMS threshold
            inference_type:
                - full: full-body inference with both body and hand decoders
                - body: inference with body decoder only (still full-body output)
                - hand: inference with hand decoder only (only hand output)
        """

        # clear all cached results
        self.batch = None
        self.image_embeddings = None
        self.output = None
        self.prev_prompt = []
        torch.cuda.empty_cache()

        if type(img) == str:
            img = load_image(img, backend="cv2", image_format="bgr")
            image_format = "bgr"
        else:
            print("####### Please make sure the input image is in RGB format")
            image_format = "rgb"
        height, width = img.shape[:2]

        if bboxes is not None:
            boxes = bboxes.reshape(-1, 4)
            self.is_crop = True
        elif self.detector is not None:
            if image_format == "rgb":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                image_format = "bgr"
            print("Running object detector...")
            boxes = self.detector.run_human_detection(
                img,
                det_cat_id=det_cat_id,
                bbox_thr=bbox_thr,
                nms_thr=nms_thr,
                default_to_full_image=False,
            )
            print("Found boxes:", boxes)
            self.is_crop = True
        else:
            boxes = np.array([0, 0, width, height]).reshape(1, 4)
            self.is_crop = False

        # If there are no detected humans, don't run prediction
        if len(boxes) == 0:
            return []

        # The following models expect RGB images instead of BGR
        if image_format == "bgr":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Handle masks - either provided externally or generated via SAM2
        masks_score = None
        if masks is not None:
            # Use provided masks - ensure they match the number of detected boxes
            print(f"Using provided masks: {masks.shape}")
            assert (
                bboxes is not None
            ), "Mask-conditioned inference requires bboxes input!"
            masks = masks.reshape(-1, height, width, 1).astype(np.uint8)
            masks_score = np.ones(
                len(masks), dtype=np.float32
            )  # Set high confidence for provided masks
            use_mask = True
        elif use_mask and self.sam is not None:
            print("Running SAM to get mask from bbox...")
            # Generate masks using SAM2
            masks, masks_score = self.sam.run_sam(img, boxes)
        else:
            masks, masks_score = None, None

        #################### Construct batch data samples ####################
        batch = prepare_batch(img, self.transform, boxes, masks, masks_score)

        #################### Run model inference on an image ####################
        batch = recursive_to(batch, "cuda")
        self.model._initialize_batch(batch)

        # Handle camera intrinsics
        # - either provided externally or generated via default FOV estimator
        if cam_int is not None:
            print("Using provided camera intrinsics...")
            cam_int = cam_int.to(batch["img"])
            batch["cam_int"] = cam_int.clone()
        elif self.fov_estimator is not None:
            print("Running FOV estimator ...")
            input_image = batch["img_ori"][0].data
            cam_int = self.fov_estimator.get_cam_intrinsics(input_image).to(
                batch["img"]
            )
            batch["cam_int"] = cam_int.clone()
        else:
            cam_int = batch["cam_int"].clone()

        outputs = self.model.run_inference(
            img,
            batch,
            inference_type=inference_type,
            transform_hand=self.transform_hand,
            thresh_wrist_angle=self.thresh_wrist_angle,
        )
        if inference_type == "full":
            pose_output, batch_lhand, batch_rhand, _, _ = outputs
        else:
            pose_output = outputs

        out = pose_output["mhr"]
        out = recursive_to(out, "cpu")
        out = recursive_to(out, "numpy")
        all_out = []
        for idx in range(batch["img"].shape[1]):
            all_out.append(
                {
                    "bbox": batch["bbox"][0, idx].cpu().numpy(),
                    "focal_length": out["focal_length"][idx],
                    "pred_keypoints_3d": out["pred_keypoints_3d"][idx],
                    "pred_keypoints_2d": out["pred_keypoints_2d"][idx],
                    "pred_vertices": out["pred_vertices"][idx],
                    "pred_cam_t": out["pred_cam_t"][idx],
                    "pred_pose_raw": out["pred_pose_raw"][idx],
                    "global_rot": out["global_rot"][idx],
                    "body_pose_params": out["body_pose"][idx],
                    "hand_pose_params": out["hand"][idx],
                    "scale_params": out["scale"][idx],
                    "shape_params": out["shape"][idx],
                    "expr_params": out["face"][idx],
                    "mask": masks[idx] if masks is not None else None,
                    "pred_joint_coords": out["pred_joint_coords"][idx],
                    "pred_global_rots": out["joint_global_rots"][idx],
                    "mhr_model_params": out["mhr_model_params"][idx],
                }
            )

            if inference_type == "full":
                all_out[-1]["lhand_bbox"] = np.array(
                    [
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][0]
                            - batch_lhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][1]
                            - batch_lhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][0]
                            + batch_lhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][1]
                            + batch_lhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )
                all_out[-1]["rhand_bbox"] = np.array(
                    [
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][0]
                            - batch_rhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][1]
                            - batch_rhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][0]
                            + batch_rhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][1]
                            + batch_rhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )

        return all_out

    @torch.no_grad()
    def process_video_batch(
        self,
        frames_bgr: List[np.ndarray],
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "body",
        cam_int: Optional[torch.Tensor] = None,
    ):
        """Fast batched inference on a chunk of video frames.

        This processes each frame independently for detection (and optionally masks),
        then flattens all people across the chunk into a single [1, N, ...] batch
        and slices the outputs back per-frame.

        Notes:
            - Only body-only inference is supported (inference_type='body').
            - A single shared camera intrinsic matrix is used for all frames.
        """

        if inference_type != "body":
            raise ValueError(
                "process_video_batch only supports inference_type='body' for batched video inference"
            )

        if len(frames_bgr) == 0:
            return []

        height0, width0 = frames_bgr[0].shape[:2]
        for i, fr in enumerate(frames_bgr):
            if fr.shape[:2] != (height0, width0):
                raise ValueError(
                    f"All frames in a chunk must share resolution; got frame0={(height0, width0)} vs frame{i}={fr.shape[:2]}"
                )

        # Shared intrinsics for batching: [1, 3, 3]
        if cam_int is None:
            cam_int = torch.tensor(
                [
                    [
                        [(height0**2 + width0**2) ** 0.5, 0.0, width0 / 2.0],
                        [0.0, (height0**2 + width0**2) ** 0.5, height0 / 2.0],
                        [0.0, 0.0, 1.0],
                    ]
                ],
                dtype=torch.float32,
            )
        elif isinstance(cam_int, np.ndarray):
            cam_int = torch.from_numpy(cam_int)
        if cam_int.dim() == 2:
            cam_int = cam_int.unsqueeze(0)

        people_per_frame: List[int] = []
        frame_boxes: List[np.ndarray] = []
        frame_masks: List[Optional[np.ndarray]] = []
        frame_masks_score: List[Optional[np.ndarray]] = []
        frames_rgb: List[np.ndarray] = []

        # 1) Detection (and optional masks) per frame.
        for fr_bgr in frames_bgr:
            h, w = fr_bgr.shape[:2]

            if self.detector is not None:
                boxes = self.detector.run_human_detection(
                    fr_bgr,
                    det_cat_id=det_cat_id,
                    bbox_thr=bbox_thr,
                    nms_thr=nms_thr,
                    default_to_full_image=False,
                )
                boxes = boxes.reshape(-1, 4)
            else:
                boxes = np.array([0, 0, w, h], dtype=np.float32).reshape(1, 4)

            frame_rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)

            masks, masks_score = None, None
            if use_mask:
                if self.sam is None:
                    raise ValueError("use_mask=True requires a human_segmentor (SAM) to be provided")
                if len(boxes) > 0:
                    masks, masks_score = self.sam.run_sam(frame_rgb, boxes)
                    if masks is not None:
                        masks = masks.reshape(-1, h, w, 1).astype(np.uint8)

            people_per_frame.append(int(len(boxes)))
            frame_boxes.append(boxes)
            frame_masks.append(masks)
            frame_masks_score.append(masks_score)
            frames_rgb.append(frame_rgb)

        total_people = int(sum(people_per_frame))
        if total_people == 0:
            return [[] for _ in frames_bgr]

        # 2) Build [1, N, ...] merged batch.
        merged = None
        flat_masks_for_output: List[Optional[np.ndarray]] = []

        for i, (frame_rgb, boxes, masks, masks_score) in enumerate(
            zip(frames_rgb, frame_boxes, frame_masks, frame_masks_score)
        ):
            if len(boxes) == 0:
                continue

            batch_i = prepare_batch(
                frame_rgb,
                self.transform,
                boxes,
                masks,
                masks_score,
                cam_int=cam_int,
            )

            if merged is None:
                merged = batch_i
            else:
                for key in [
                    "img",
                    "img_size",
                    "ori_img_size",
                    "bbox_center",
                    "bbox_scale",
                    "bbox",
                    "affine_trans",
                    "mask",
                    "mask_score",
                    "person_valid",
                ]:
                    if key in merged:
                        merged[key] = torch.cat([merged[key], batch_i[key]], dim=1)

            if masks is None:
                flat_masks_for_output.extend([None] * len(boxes))
            else:
                flat_masks_for_output.extend([masks[j] for j in range(len(boxes))])

        assert merged is not None, "Internal error: merged batch was not constructed"

        # 3) Run model once.
        merged = recursive_to(merged, "cuda")
        cam_int_cuda = cam_int.to(merged["img"]).clone()
        merged["cam_int"] = cam_int_cuda
        self.model._initialize_batch(merged)

        outputs = self.model.run_inference(
            frames_rgb[0],
            merged,
            inference_type="body",
            transform_hand=self.transform_hand,
            thresh_wrist_angle=self.thresh_wrist_angle,
        )
        pose_output = outputs

        out = recursive_to(pose_output["mhr"], "cpu")
        out = recursive_to(out, "numpy")

        # 4) Flatten person outputs.
        flat_people = []
        for idx in range(merged["img"].shape[1]):
            flat_people.append(
                {
                    "bbox": merged["bbox"][0, idx].cpu().numpy(),
                    "focal_length": out["focal_length"][idx],
                    "pred_keypoints_3d": out["pred_keypoints_3d"][idx],
                    "pred_keypoints_2d": out["pred_keypoints_2d"][idx],
                    "pred_vertices": out["pred_vertices"][idx],
                    "pred_cam_t": out["pred_cam_t"][idx],
                    "pred_pose_raw": out["pred_pose_raw"][idx],
                    "global_rot": out["global_rot"][idx],
                    "body_pose_params": out["body_pose"][idx],
                    "hand_pose_params": out["hand"][idx],
                    "scale_params": out["scale"][idx],
                    "shape_params": out["shape"][idx],
                    "expr_params": out["face"][idx],
                    "mask": flat_masks_for_output[idx],
                    "pred_joint_coords": out["pred_joint_coords"][idx],
                    "pred_global_rots": out["joint_global_rots"][idx],
                    "mhr_model_params": out["mhr_model_params"][idx],
                }
            )

        # 5) Slice back to per-frame lists.
        outputs_per_frame: List[List[dict]] = []
        cursor = 0
        for k in people_per_frame:
            if k == 0:
                outputs_per_frame.append([])
            else:
                outputs_per_frame.append(flat_people[cursor : cursor + k])
                cursor += k

        return outputs_per_frame
