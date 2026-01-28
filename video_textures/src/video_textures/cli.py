"""Command-line interface for video textures."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from video_textures import (
    video_volume,
    compute_similarity_metric,
    transition_difference,
    find_biggest_loop,
    synthesize_loop,
)
from video_textures.textures import (
    compute_edge_similarity_metric,
    markov_chain_generator,
    generate_blended_sequence,
    generate_graphcut_sequence,
    graphcut_textures_synthesize,
)
from video_textures.io import read_images, write_images, frames_to_gif, frames_to_mp4


def viz_difference(diff: np.ndarray) -> np.ndarray:
    """Normalize difference matrix for visualization."""
    return (((diff - diff.min()) / (diff.max() - diff.min())) * 255).astype(np.uint8)


def run_texture(
    images: list,
    alpha: float,
    use_edge: bool = False,
    edge_canny_low: int = 50,
    edge_canny_high: int = 150,
    edge_blur_ksize: int = 5,
    edge_blur_sigma: float = 1.0,
    edge_downscale: float = 1.0,
) -> tuple:
    """Run the video texture extraction pipeline.

    Parameters
    ----------
    images : list
        List of image frames.
    alpha : float
        Loop size vs smoothness tradeoff parameter.
    use_edge : bool
        If True, use edge-based similarity instead of pixel-based.

    Returns
    -------
    tuple
        (similarity_viz, transition_viz, score_viz, loop_frames, similarity, start, end)
    """
    print("Building video volume...")
    vol = video_volume(images)

    if use_edge:
        print("Computing edge-based similarity metric...")
        ssd_diff = compute_edge_similarity_metric(
            vol,
            canny_low=edge_canny_low,
            canny_high=edge_canny_high,
            blur_ksize=edge_blur_ksize,
            blur_sigma=edge_blur_sigma,
            downscale=edge_downscale,
        )
    else:
        print("Computing similarity metric...")
        ssd_diff = compute_similarity_metric(vol)

    print("Computing transition differences...")
    trans_diff = transition_difference(ssd_diff)

    print("Finding optimal loop...")
    start, end = find_biggest_loop(trans_diff, alpha)
    print(f"Loop bounds: ({start}, {end}) - {end - start + 1} frames")

    # Compute score visualization
    score_matrix = np.zeros(trans_diff.shape, dtype=np.float64)
    for i in range(trans_diff.shape[0]):
        for j in range(trans_diff.shape[1]):
            score_matrix[i, j] = alpha * (j - i) - trans_diff[j, i]

    return (
        viz_difference(ssd_diff),
        viz_difference(trans_diff),
        viz_difference(score_matrix),
        synthesize_loop(vol, start, end),
        ssd_diff,  # similarity matrix for Markov chain
        start,
        end,
    )


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Create infinitely looping video textures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default candle demo
  video-textures --demo

  # Process custom images
  video-textures --input ./my_frames --output ./output --alpha 0.5

  # Extract frames from video first
  video-textures --extract video.mp4 --output ./frames
        """,
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with included candle sample",
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        help="Input directory containing image frames",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("output"),
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--alpha", "-a",
        type=float,
        default=None,
        help="Loop size tradeoff parameter (default: 0.015 for demo, 0.5 otherwise)",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Also create a GIF of the loop (requires ffmpeg)",
    )
    parser.add_argument(
        "--mp4",
        action="store_true",
        help="Also create an MP4 video (requires ffmpeg)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="FPS for output GIF (default: 30)",
    )
    parser.add_argument(
        "--extract",
        type=Path,
        help="Extract frames from video file instead of processing",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=200,
        help="Maximum frames to extract from video (default: 200)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Scale factor when extracting frames (default: 1.0)",
    )
    parser.add_argument(
        "--duration", "-d",
        type=float,
        help="Output duration in seconds (generates longer video than input)",
    )
    parser.add_argument(
        "--markov",
        action="store_true",
        help="Use Markov chain for natural variation (instead of simple loop repetition)",
    )
    parser.add_argument(
        "--markov-blend",
        action="store_true",
        help="Blend Markov chain jumps with crossfades (smoother transitions)",
    )
    parser.add_argument(
        "--markov-graphcut",
        action="store_true",
        help="Use graph-cut seams at Markov jumps (requires PyMaxflow)",
    )
    parser.add_argument(
        "--graphcut-full",
        action="store_true",
        help="Run full Graphcut Textures synthesis (requires PyMaxflow)",
    )
    parser.add_argument(
        "--jump-threshold",
        type=float,
        default=10,
        help="Percentile threshold for Markov jumps (lower = fewer jumps, default: 10)",
    )
    parser.add_argument(
        "--crossfade-frames",
        type=int,
        default=8,
        help="Frames to crossfade during Markov jumps (default: 8)",
    )
    parser.add_argument(
        "--graphcut-frames",
        type=int,
        default=8,
        help="Frames in the graph-cut seam block (default: 8)",
    )
    parser.add_argument(
        "--graphcut-method",
        choices=["random", "entire", "subpatch"],
        default="subpatch",
        help="Graphcut Textures placement method (default: subpatch)",
    )
    parser.add_argument(
        "--graphcut-iters",
        type=int,
        default=30,
        help="Graphcut Textures iterations (default: 30)",
    )
    parser.add_argument(
        "--graphcut-candidates",
        type=int,
        default=200,
        help="Graphcut Textures candidate offsets (default: 200)",
    )
    parser.add_argument(
        "--graphcut-k",
        type=float,
        default=0.1,
        help="Graphcut Textures randomness k (default: 0.1)",
    )
    parser.add_argument(
        "--graphcut-subpatch-frames",
        type=int,
        default=16,
        help="Subpatch frames for Graphcut Textures (default: 16)",
    )
    parser.add_argument(
        "--graphcut-subpatch-height",
        type=int,
        default=64,
        help="Subpatch height for Graphcut Textures (default: 64)",
    )
    parser.add_argument(
        "--graphcut-subpatch-width",
        type=int,
        default=64,
        help="Subpatch width for Graphcut Textures (default: 64)",
    )
    parser.add_argument(
        "--graphcut-no-grad-cost",
        action="store_true",
        help="Disable gradient-weighted seam cost for Graphcut Textures",
    )
    parser.add_argument(
        "--graphcut-spatial",
        action="store_true",
        help="Allow spatial offsets for Graphcut Textures placement",
    )
    parser.add_argument(
        "--graphcut-search",
        choices=["sample", "grid", "fft"],
        default="sample",
        help="Offset search mode for Graphcut Textures (default: sample)",
    )
    parser.add_argument(
        "--graphcut-stride-t",
        type=int,
        default=1,
        help="Time stride for grid search (default: 1)",
    )
    parser.add_argument(
        "--graphcut-stride-y",
        type=int,
        default=4,
        help="Height stride for grid search (default: 4)",
    )
    parser.add_argument(
        "--graphcut-stride-x",
        type=int,
        default=4,
        help="Width stride for grid search (default: 4)",
    )
    parser.add_argument(
        "--edge",
        action="store_true",
        help="Use edge-based similarity (better for hard cuts, less noticeable transitions)",
    )
    parser.add_argument(
        "--edge-canny-low",
        type=int,
        default=50,
        help="Canny low threshold for edge similarity (default: 50)",
    )
    parser.add_argument(
        "--edge-canny-high",
        type=int,
        default=150,
        help="Canny high threshold for edge similarity (default: 150)",
    )
    parser.add_argument(
        "--edge-blur",
        type=int,
        default=5,
        help="Gaussian blur kernel size for edge maps (odd, default: 5; set <=1 to disable)",
    )
    parser.add_argument(
        "--edge-blur-sigma",
        type=float,
        default=1.0,
        help="Gaussian blur sigma for edge maps (default: 1.0)",
    )
    parser.add_argument(
        "--edge-downscale",
        type=float,
        default=1.0,
        help="Downscale factor for edge maps (default: 1.0)",
    )

    args = parser.parse_args()

    # Handle frame extraction mode
    if args.extract:
        from video_textures.io import extract_frames_from_video

        print(f"Extracting frames from {args.extract}...")
        count = extract_frames_from_video(
            args.extract,
            args.output,
            max_frames=args.max_frames,
            scale=args.scale,
        )
        print(f"Extracted {count} frames to {args.output}")
        return 0

    # Determine input directory
    if args.demo:
        # Look for sample data in package or current directory
        sample_paths = [
            Path(__file__).parent / "data" / "candle",
            Path("videos") / "source" / "candle",
            Path("data") / "candle",
        ]
        input_dir = None
        for p in sample_paths:
            if p.exists():
                input_dir = p
                break

        if input_dir is None:
            print("Demo data not found. Please provide --input directory.")
            return 1

        if args.alpha is None:
            args.alpha = 0.015  # Tuned for candle demo
    elif args.input:
        input_dir = args.input
        if args.alpha is None:
            args.alpha = 0.5  # Default for custom input
    else:
        parser.print_help()
        return 1

    print(f"Reading images from {input_dir}...")
    try:
        images = read_images(input_dir)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Error: {e}")
        return 1

    print(f"Loaded {len(images)} frames")
    print(f"Processing with alpha = {args.alpha}")
    if args.edge:
        print("Using edge-based similarity")

    diff1, diff2, diff3, loop_frames, similarity, start, end = run_texture(
        images,
        args.alpha,
        use_edge=args.edge,
        edge_canny_low=args.edge_canny_low,
        edge_canny_high=args.edge_canny_high,
        edge_blur_ksize=args.edge_blur,
        edge_blur_sigma=args.edge_blur_sigma,
        edge_downscale=args.edge_downscale,
    )

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output / "frames"
    frames_dir.mkdir(exist_ok=True)

    # Save difference matrices
    cv2.imwrite(str(args.output / "similarity.png"), diff1)
    cv2.imwrite(str(args.output / "transition.png"), diff2)
    cv2.imwrite(str(args.output / "score.png"), diff3)
    print(f"Saved visualization matrices to {args.output}")

    # Generate output frames
    if args.duration or args.graphcut_full:
        if args.duration:
            target_frames = int(args.duration * args.fps)
            print(f"Generating {target_frames} frames ({args.duration}s at {args.fps}fps)...")
        else:
            target_frames = len(images)
            print(
                "Graphcut Textures enabled without --duration; "
                f"using input length ({target_frames} frames)"
            )

        if args.graphcut_full:
            output_frames = graphcut_textures_synthesize(
                images,
                target_frames,
                method=args.graphcut_method,
                iterations=args.graphcut_iters,
                candidates=args.graphcut_candidates,
                k=args.graphcut_k,
                subpatch_frames=args.graphcut_subpatch_frames,
                subpatch_height=args.graphcut_subpatch_height,
                subpatch_width=args.graphcut_subpatch_width,
                use_grad_cost=not args.graphcut_no_grad_cost,
                spatial_offsets=args.graphcut_spatial,
                search_mode=args.graphcut_search,
                stride_t=args.graphcut_stride_t,
                stride_y=args.graphcut_stride_y,
                stride_x=args.graphcut_stride_x,
            )
            print(
                f"Generated {len(output_frames)} frames using full Graphcut Textures "
                f"(method={args.graphcut_method})"
            )
        elif args.markov_graphcut:
            output_frames = generate_graphcut_sequence(
                images,
                similarity,
                target_frames,
                start=start,
                end=end,
                threshold_percentile=args.jump_threshold,
                overlap_frames=args.graphcut_frames,
            )
            print(
                f"Generated {len(output_frames)} frames using graph-cut Markov "
                f"(overlap {args.graphcut_frames} frames)"
            )
        elif args.markov_blend:
            output_frames = generate_blended_sequence(
                images,
                similarity,
                target_frames,
                start=start,
                end=end,
                threshold_percentile=args.jump_threshold,
                crossfade_frames=args.crossfade_frames,
            )
            print(
                f"Generated {len(output_frames)} frames using blended Markov chain "
                f"(crossfade {args.crossfade_frames} frames)"
            )
        elif args.markov:
            # Markov chain with hard cuts (jumps only to very similar frames)
            frame_gen = markov_chain_generator(
                similarity,
                start,
                end,
                threshold_percentile=args.jump_threshold,
            )
            output_frames = [images[next(frame_gen)] for _ in range(target_frames)]
            print(f"Generated {len(output_frames)} frames using Markov chain")
        else:
            # Simple loop repetition
            loop_len = len(loop_frames)
            repeats = (target_frames // loop_len) + 1
            output_frames = (loop_frames * repeats)[:target_frames]
            print(f"Generated {len(output_frames)} frames by repeating {loop_len}-frame loop")
    else:
        output_frames = loop_frames

    # Save frames
    write_images(output_frames, frames_dir)
    print(f"Saved {len(output_frames)} frames to {frames_dir}")

    # Optionally create GIF
    if args.gif:
        gif_path = args.output / "loop.gif"
        print(f"Creating GIF at {gif_path}...")
        if frames_to_gif(frames_dir, gif_path, fps=args.fps):
            print(f"GIF created: {gif_path}")
        else:
            print("GIF creation failed (is ffmpeg installed?)")

    # Optionally create MP4
    if args.mp4:
        mp4_path = args.output / "video.mp4"
        print(f"Creating MP4 at {mp4_path}...")
        if frames_to_mp4(frames_dir, mp4_path, fps=args.fps):
            print(f"MP4 created: {mp4_path}")
        else:
            print("MP4 creation failed (is ffmpeg installed?)")

    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
