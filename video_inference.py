# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse
import os
import subprocess
import time
from typing import List

# Strict headless EGL requirement: must be set before importing pyrender.
os.environ["PYOPENGL_PLATFORM"] = "egl"

import cv2
import numpy as np
import pyrender
import torch
import trimesh

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body


pred_color = np.array([245 / 255, 149 / 255, 66 / 255], dtype=np.float32)


def _create_raymond_lights() -> List[pyrender.Node]:
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])

    nodes = []
    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)

        z = np.array([xp, yp, zp])
        z = z / np.linalg.norm(z)
        x = np.array([-z[1], z[0], 0.0])
        if np.linalg.norm(x) == 0:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)

        matrix = np.eye(4)
        matrix[:3, :3] = np.c_[x, y, z]
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
                matrix=matrix,
            )
        )

    return nodes


def render_overlay_bgr(
    frame_bgr: np.ndarray,
    people_outputs: List[dict],
    faces: np.ndarray,
    renderer: pyrender.OffscreenRenderer,
) -> np.ndarray:
    """Render all meshes for a frame onto the original BGR frame."""

    if len(people_outputs) == 0:
        return frame_bgr

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]

    # One scene with multiple meshes
    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=(0.3, 0.3, 0.3))

    # Camera intrinsics: fx=fy=focal_length, cx=W/2, cy=H/2
    focal_length = float(people_outputs[0]["focal_length"])
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length,
        fy=focal_length,
        cx=w / 2.0,
        cy=h / 2.0,
        zfar=1e12,
    )
    scene.add(camera, pose=np.eye(4))

    for ln in _create_raymond_lights():
        scene.add_node(ln)

    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        baseColorFactor=(float(pred_color[0]), float(pred_color[1]), float(pred_color[2]), 1.0),
    )

    for pid, person in enumerate(people_outputs):
        verts = person["pred_vertices"].copy()
        cam_t = person["pred_cam_t"].copy()

        # Match sam_3d_body.visualization.renderer.Renderer behavior:
        # it places the *camera* at cam_t (with x flipped) and keeps the mesh at origin.
        # For a shared camera across multiple meshes, we equivalently translate each mesh
        # by the negative of that camera translation.
        camera_translation = cam_t.copy()
        camera_translation[0] *= -1.0

        mesh = trimesh.Trimesh(verts, faces)
        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)

        mesh_pr = pyrender.Mesh.from_trimesh(mesh, material=material)

        pose = np.eye(4)
        pose[:3, 3] = -camera_translation
        scene.add(mesh_pr, name=f"mesh_{pid}", pose=pose)

    rgba, _depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    rgba = rgba.astype(np.float32) / 255.0

    alpha = rgba[:, :, 3:4]
    comp = rgba[:, :, :3] * alpha + (1.0 - alpha) * (frame_rgb.astype(np.float32) / 255.0)
    comp_rgb = (np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8)

    return cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR)


def _default_output_path(video_path: str) -> str:
    base = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join("./output", f"{base}_overlay.mp4")


def main(args: argparse.Namespace) -> None:
    out_dir = os.path.dirname(args.output_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    # Use command-line args or environment variables (match demo.py)
    mhr_path = args.mhr_path or os.environ.get("SAM3D_MHR_PATH", "")
    if mhr_path == "":
        # Mirror demo.py convention but also provide a sensible default for this repo.
        mhr_path = os.path.join(os.path.dirname(args.checkpoint_path), "assets", "mhr_model.pt")
    detector_path = args.detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
    segmentor_path = args.segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")

    if args.fov_name:
        raise ValueError("video_inference.py does not support --fov_name (batched video uses shared intrinsics)")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=mhr_path)

    human_detector, human_segmentor = None, None
    if args.detector_name:
        from tools.build_detector import HumanDetector

        human_detector = HumanDetector(name=args.detector_name, device=device, path=detector_path)

    if args.use_mask:
        from tools.build_sam import HumanSegmentor

        if (args.segmentor_name == "sam2" and len(segmentor_path)) or args.segmentor_name != "sam2":
            human_segmentor = HumanSegmentor(name=args.segmentor_name, device=device, path=segmentor_path)
        else:
            raise ValueError("--use_mask requires a valid --segmentor_name/--segmentor_path")

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=human_segmentor,
        fov_estimator=None,
    )

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = float(args.fps)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    max_frames = int(args.max_frames)
    if max_frames > 0:
        total_to_process = max_frames
    else:
        total_to_process = total_frames if total_frames > 0 else 0

    tmp_path = os.path.join(out_dir, "temp_overlay.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)

    print(f"[video] path={args.video_path}")
    print(f"[video] resolution={width}x{height} fps={fps}")
    if total_frames > 0:
        print(f"[video] frames={total_frames}")
    if max_frames > 0:
        print(f"[run] max_frames={max_frames}")
    print(f"[run] batch_size_frames={args.batch_size_frames} use_mask={args.use_mask}")
    print(f"[out] temp={tmp_path}")

    frames_chunk: List[np.ndarray] = []
    processed_frames = 0
    chunk_idx = 0
    start_t = time.time()

    if total_to_process > 0 and tqdm is not None:
        pbar = tqdm(total=total_to_process, desc="frames", unit="frame")
    else:
        pbar = None

    try:
        while True:
            if max_frames > 0 and processed_frames >= max_frames:
                break

            ok, frame_bgr = cap.read()
            if not ok:
                break

            frames_chunk.append(frame_bgr)
            processed_frames += 1
            if pbar is not None:
                pbar.update(1)

            if len(frames_chunk) < args.batch_size_frames and not (
                max_frames > 0 and processed_frames >= max_frames
            ):
                continue

            chunk_idx += 1
            t0 = time.time()
            outputs_per_frame = estimator.process_video_batch(
                frames_chunk,
                bbox_thr=args.bbox_thresh,
                nms_thr=args.nms_thr,
                use_mask=args.use_mask,
                inference_type="body",
            )
            t_infer = time.time() - t0

            t1 = time.time()
            n_people = 0
            for fr_bgr, people_out in zip(frames_chunk, outputs_per_frame):
                n_people += len(people_out)
                out_bgr = render_overlay_bgr(fr_bgr, people_out, estimator.faces, renderer)
                writer.write(out_bgr)
            t_render = time.time() - t1

            if args.log_every > 0 and (chunk_idx % args.log_every == 0):
                elapsed = time.time() - start_t
                fps_eff = processed_frames / max(elapsed, 1e-6)
                print(
                    f"[chunk {chunk_idx}] frames={processed_frames} "
                    f"people={n_people} infer={t_infer:.2f}s render={t_render:.2f}s "
                    f"avg_fps={fps_eff:.2f}"
                )

            frames_chunk = []

    finally:
        cap.release()
        writer.release()
        renderer.delete()
        if pbar is not None:
            pbar.close()

    # Re-encode to H.264 MP4 (like sam3 visualization_utils.py)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            tmp_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            args.output_path,
        ]
    )
    os.remove(tmp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAM 3D Body - Batched Video Mesh Overlay",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--video_path", required=True, type=str, help="Path to input video (.mp4)")
    parser.add_argument("--checkpoint_path", required=True, type=str, help="Path to SAM 3D Body checkpoint")
    parser.add_argument(
        "--output_path",
        default=None,
        type=str,
        help="Path to output video (default: ./output/<video>_overlay.mp4)",
    )

    parser.add_argument("--batch_size_frames", default=8, type=int, help="Frames per chunk")
    parser.add_argument("--bbox_thresh", default=0.8, type=float, help="Detection bbox threshold")
    parser.add_argument("--nms_thr", default=0.3, type=float, help="Detection NMS threshold")
    parser.add_argument("--use_mask", action="store_true", default=False, help="Use mask-conditioned inference")
    parser.add_argument("--fps", default=30, type=float, help="Fallback FPS if video FPS is 0")
    parser.add_argument(
        "--log_every",
        default=1,
        type=int,
        help="Print progress every N chunks (0 to disable)",
    )
    parser.add_argument(
        "--max_frames",
        default=0,
        type=int,
        help="Process at most this many frames (0 = all)",
    )

    parser.add_argument("--detector_name", default="vitdet", type=str)
    parser.add_argument("--segmentor_name", default="sam2", type=str)
    parser.add_argument("--fov_name", default="", type=str)

    parser.add_argument("--detector_path", default="", type=str)
    parser.add_argument("--segmentor_path", default="", type=str)
    parser.add_argument("--mhr_path", default="", type=str)

    args = parser.parse_args()
    if args.output_path is None:
        args.output_path = _default_output_path(args.video_path)

    main(args)
