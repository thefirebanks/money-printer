"""Video Textures core algorithms.

This module implements the video texture algorithm described in:
"Video Textures" (Schödl et al., SIGGRAPH 2000)
http://cs.colby.edu/courses/F07/cs397/papers/schodl-videoTextures-sig00.pdf
"""

import cv2
import numpy as np
import scipy.signal
from numpy.typing import NDArray
try:
    import maxflow
except ImportError:  # pragma: no cover - optional dependency
    maxflow = None


def video_volume(images: list[NDArray[np.uint8]]) -> NDArray[np.uint8]:
    """Create a video volume (4-d numpy array) from the image list.

    Parameters
    ----------
    images : list
        A list of frames. Each element contains a numpy array representing
        a color image with shape (rows, cols, 3).

    Returns
    -------
    numpy.ndarray
        A 4D numpy array with dimensions (num_frames, rows, cols, 3).
    """
    return np.array(images)


def compute_similarity_metric(video_volume: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Compute the differences between each pair of frames in the video volume.

    Calculates the root sum square deviation (rssd) score for each pair of frames
    and normalizes by the average value to control for resolution differences.

    Parameters
    ----------
    video_volume : numpy.ndarray
        A 4D numpy array with dimensions (num_frames, rows, cols, 3).
    canny_low : int
        Lower hysteresis threshold for Canny (default 50).
    canny_high : int
        Upper hysteresis threshold for Canny (default 150).
    blur_ksize : int
        Gaussian blur kernel size for edge smoothing (odd, default 5). Set <=1 to disable.
    blur_sigma : float
        Gaussian blur sigma for edge smoothing (default 1.0).
    downscale : float
        Optional downscale factor for faster, more robust edge maps (default 1.0).

    Returns
    -------
    numpy.ndarray
        A square 2D numpy array where output[i,j] contains the similarity
        score between frame i and frame j. Matrix is symmetrical with diagonal of zeros.
    """
    num_frames = video_volume.shape[0]
    sim_matrix = np.zeros((num_frames, num_frames), dtype=np.float64)

    for i in range(num_frames):
        for j in range(i + 1, num_frames):
            rssd = np.sum(
                (video_volume[i].astype(np.float64) - video_volume[j].astype(np.float64)) ** 2
            ) ** 0.5
            sim_matrix[i, j] = rssd
            sim_matrix[j, i] = rssd

    return sim_matrix / np.mean(sim_matrix)


def compute_edge_similarity_metric(
    video_volume: NDArray[np.uint8],
    canny_low: int = 50,
    canny_high: int = 150,
    blur_ksize: int = 5,
    blur_sigma: float = 1.0,
    downscale: float = 1.0,
) -> NDArray[np.float64]:
    """Compute similarity between frames using edge detection.

    Uses Canny edge detection to compare structural content rather than
    raw pixel values. This makes transitions less noticeable since we're
    matching on structure/motion rather than exact colors.

    Parameters
    ----------
    video_volume : numpy.ndarray
        A 4D numpy array with dimensions (num_frames, rows, cols, 3).

    Returns
    -------
    numpy.ndarray
        A square 2D numpy array where output[i,j] contains the edge-based
        similarity score between frame i and frame j.
    """
    num_frames = video_volume.shape[0]

    # Precompute edge maps for all frames
    edge_maps = []
    for i in range(num_frames):
        gray = cv2.cvtColor(video_volume[i], cv2.COLOR_BGR2GRAY)
        if downscale != 1.0:
            gray = cv2.resize(
                gray,
                None,
                fx=downscale,
                fy=downscale,
                interpolation=cv2.INTER_AREA,
            )
        edges = cv2.Canny(gray, canny_low, canny_high)
        if blur_ksize and blur_ksize > 1:
            ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
            edges = cv2.GaussianBlur(edges, (ksize, ksize), blur_sigma)
        edge_maps.append(edges.astype(np.float64) / 255.0)

    sim_matrix = np.zeros((num_frames, num_frames), dtype=np.float64)

    for i in range(num_frames):
        for j in range(i + 1, num_frames):
            # Compare edge maps
            rssd = np.sum((edge_maps[i] - edge_maps[j]) ** 2) ** 0.5
            sim_matrix[i, j] = rssd
            sim_matrix[j, i] = rssd

    mean_val = np.mean(sim_matrix)
    if mean_val > 0:
        sim_matrix /= mean_val

    return sim_matrix


def compute_optical_flow_similarity(video_volume: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Compute similarity between frames using optical flow magnitude.

    Compares the motion patterns between consecutive frames. Frames with
    similar motion patterns will have low distance scores.

    Parameters
    ----------
    video_volume : numpy.ndarray
        A 4D numpy array with dimensions (num_frames, rows, cols, 3).

    Returns
    -------
    numpy.ndarray
        A square 2D numpy array of motion-based similarity scores.
    """
    num_frames = video_volume.shape[0]

    # Compute optical flow magnitude for each frame transition
    flow_maps = []
    for i in range(num_frames):
        curr_gray = cv2.cvtColor(video_volume[i], cv2.COLOR_BGR2GRAY)
        next_gray = cv2.cvtColor(video_volume[(i + 1) % num_frames], cv2.COLOR_BGR2GRAY)

        # Compute dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            curr_gray, next_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        # Compute magnitude
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        flow_maps.append(mag)

    sim_matrix = np.zeros((num_frames, num_frames), dtype=np.float64)

    for i in range(num_frames):
        for j in range(i + 1, num_frames):
            # Compare flow magnitude patterns
            rssd = np.sum((flow_maps[i] - flow_maps[j]) ** 2) ** 0.5
            sim_matrix[i, j] = rssd
            sim_matrix[j, i] = rssd

    mean_val = np.mean(sim_matrix)
    if mean_val > 0:
        sim_matrix /= mean_val

    return sim_matrix


def _binomial_filter_5() -> NDArray[np.float64]:
    """Return a binomial filter of length 5.

    Returns
    -------
    numpy.ndarray
        A 5-element numpy array representing a binomial filter.
    """
    return np.array([1 / 16.0, 1 / 4.0, 3 / 8.0, 1 / 4.0, 1 / 16.0], dtype=np.float64)


def transition_difference(similarity: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute transition costs between frames accounting for dynamics.

    Applies a binomial filter along the diagonal to weight neighboring frame
    transitions, producing smoother loops.

    Parameters
    ----------
    similarity : numpy.ndarray
        A similarity matrix as produced by compute_similarity_metric.

    Returns
    -------
    numpy.ndarray
        A difference matrix that accounts for preceding and following frames.
        The output is 4 rows/columns smaller due to the convolution.
    """
    kernel = np.diag(_binomial_filter_5())
    return scipy.signal.convolve2d(similarity, kernel, mode="valid")


def find_biggest_loop(
    transition_diff: NDArray[np.float64], alpha: float
) -> tuple[int, int]:
    """Find the longest and smoothest loop given the difference matrix.

    Finds the optimal start/end indices that maximize:
        score = alpha * (j - i) - transition_diff[j, i]

    Parameters
    ----------
    transition_diff : numpy.ndarray
        A square 2D array containing transition costs between frames.
    alpha : float
        Weight for loop size vs transition cost. Larger alphas favor longer loops.

    Returns
    -------
    tuple[int, int]
        The (start, end) frame indices of the optimal loop, corrected for
        the rows/columns lost due to binomial filtering.
    """
    n = transition_diff.shape[0]
    score_max = 0.0
    start = 0
    end = 0

    for i in range(n):
        for j in range(n):
            score = alpha * (j - i) - transition_diff[j, i]
            if score > score_max:
                score_max = score
                start = i
                end = j

    # Correct for the 2 rows/cols lost on each side from convolution
    start += 2
    end += 2

    return start, end


def synthesize_loop(
    video_volume: NDArray[np.uint8], start: int, end: int
) -> list[NDArray[np.uint8]]:
    """Extract the loop frames from the video volume.

    Parameters
    ----------
    video_volume : numpy.ndarray
        A (num_frames, height, width, 3) array.
    start : int
        The starting frame index.
    end : int
        The ending frame index.

    Returns
    -------
    list
        A list of frame arrays with shape (height, width, 3).
    """
    return list(video_volume[start : end + 1, :, :, :])


def build_transition_probabilities(
    similarity: NDArray[np.float64],
    threshold_percentile: float = 10,
) -> NDArray[np.float64]:
    """Build transition probability matrix from similarity matrix.

    Implements the Video Textures paper (Schödl et al., SIGGRAPH 2000):
    - P_ij ∝ exp(-D(i+1, j) / sigma)
    - Only allows jumps when frames are very similar (below threshold)
    - Otherwise plays sequentially for smooth playback

    Parameters
    ----------
    similarity : numpy.ndarray
        Frame-to-frame similarity/distance matrix.
    threshold_percentile : float
        Only allow jumps to frames with distance below this percentile.
        Lower = fewer jumps, smoother playback (default 10).

    Returns
    -------
    numpy.ndarray
        Transition probability matrix P where P[i,j] is probability
        of jumping to frame j after displaying frame i.
    """
    n = similarity.shape[0]

    # Build distance matrix D where D[i,j] = cost of transitioning from i to j
    # Per the paper: we transition from i to j when successor of i (i+1) is similar to j
    # So D[i,j] = similarity[i+1, j]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        D[i, :] = similarity[i + 1, :]
    # Last frame wraps to first
    D[n - 1, :] = similarity[0, :]

    # Compute threshold - only allow jumps below this cost
    nonzero = D[D > 0]
    threshold = np.percentile(nonzero, threshold_percentile) if len(nonzero) > 0 else 0

    # Sigma for softmax - use threshold so transitions at threshold have reasonable prob
    sigma = threshold / 2 if threshold > 0 else 1.0

    # Convert costs to probabilities: P_ij ∝ exp(-D[i,j] / sigma)
    P = np.exp(-D / sigma)

    # Zero out transitions above threshold (only keep very good matches)
    P[D > threshold] = 0

    # Zero out self-transitions and near-self (no point jumping to adjacent frame)
    for i in range(n):
        P[i, i] = 0  # No self-loops
        # Keep i -> i+1 as an option (sequential)

    # Ensure sequential transition (i -> i+1) always has high base probability
    sequential_prob = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        sequential_prob[i, i + 1] = 1.0
    sequential_prob[n - 1, 0] = 1.0  # Wrap around

    # Normalize jump probabilities
    row_sums = P.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    P /= row_sums

    # Blend: mostly sequential, occasional jumps when good opportunities exist
    # 90% sequential, 10% similarity-based (but only to very similar frames)
    P = 0.9 * sequential_prob + 0.1 * P

    return P


def markov_chain_generator(
    similarity: NDArray[np.float64],
    start: int = 0,
    end: int | None = None,
    threshold_percentile: float = 10,
):
    """Generate frames using Markov chain based on the Video Textures paper.

    Implements random play from Schödl et al., SIGGRAPH 2000:
    - Mostly plays sequentially for smooth video
    - Occasionally jumps to very similar frames for variety
    - P_ij ∝ exp(-D(i+1,j)/σ), but only for very similar frames

    Parameters
    ----------
    similarity : numpy.ndarray
        Frame similarity matrix (from compute_similarity_metric).
    start : int
        Starting frame index for the loop region.
    end : int, optional
        Ending frame index. Defaults to last frame.
    threshold_percentile : float
        Only jump to frames with similarity below this percentile (default 10).
        Lower = fewer jumps, smoother playback.

    Yields
    ------
    int
        Frame indices for playback.
    """
    if end is None:
        end = similarity.shape[0] - 1

    # Extract the loop region
    sim_region = similarity[start : end + 1, start : end + 1].copy()
    frames_n = sim_region.shape[0]

    # Build transition probabilities
    P = build_transition_probabilities(sim_region, threshold_percentile=threshold_percentile)

    # Start at frame 0 of the region
    cur_frame = 0

    while True:
        yield cur_frame + start

        # Choose next frame based on transition probabilities
        probs = P[cur_frame]

        # Safety check - if somehow all zeros, go sequential
        if probs.sum() == 0:
            cur_frame = (cur_frame + 1) % frames_n
        else:
            # Normalize just in case
            probs = probs / probs.sum()
            cur_frame = np.random.choice(frames_n, p=probs)


def generate_blended_sequence(
    images: list[NDArray[np.uint8]],
    similarity: NDArray[np.float64],
    num_frames: int,
    start: int = 0,
    end: int | None = None,
    threshold_percentile: float = 10,
    crossfade_frames: int = 8,
) -> list[NDArray[np.uint8]]:
    """Generate a video sequence with crossfade blending at transitions.

    Instead of hard cuts when jumping between frames, this function
    blends over several frames to create smooth transitions.

    Based on techniques from "Fast Computation of Seamless Video Loops"
    (Liao, Finch, Hoppe - SIGGRAPH Asia 2015).

    Parameters
    ----------
    images : list
        List of source video frames.
    similarity : numpy.ndarray
        Frame similarity matrix (from compute_similarity_metric).
    num_frames : int
        Number of output frames to generate.
    start : int
        Starting frame index for the loop region.
    end : int, optional
        Ending frame index. Defaults to last frame.
    threshold_percentile : float
        Only jump to frames with similarity below this percentile.
    crossfade_frames : int
        Number of frames to blend over during transitions (default 8).

    Returns
    -------
    list
        List of output frames with smooth transitions.
    """
    if end is None:
        end = len(images) - 1

    # Extract the loop region
    loop_images = images[start : end + 1]
    sim_region = similarity[start : end + 1, start : end + 1].copy()
    frames_n = len(loop_images)

    # Build transition probabilities
    P = build_transition_probabilities(sim_region, threshold_percentile=threshold_percentile)

    output_frames = []
    cur_frame = 0

    # Track if we're in a crossfade
    in_crossfade = False
    crossfade_progress = 0
    crossfade_from_frame = 0
    crossfade_to_frame = 0

    while len(output_frames) < num_frames:
        if in_crossfade:
            # We're blending between two sequences
            alpha = crossfade_progress / crossfade_frames

            # Source frame (continuing from where we were)
            src_idx = (crossfade_from_frame + crossfade_progress) % frames_n
            # Destination frame (where we're going)
            dst_idx = (crossfade_to_frame + crossfade_progress) % frames_n

            # Blend the frames
            src_frame = loop_images[src_idx].astype(np.float64)
            dst_frame = loop_images[dst_idx].astype(np.float64)
            blended = ((1 - alpha) * src_frame + alpha * dst_frame).astype(np.uint8)

            output_frames.append(blended)
            crossfade_progress += 1

            # Check if crossfade is complete
            if crossfade_progress >= crossfade_frames:
                in_crossfade = False
                cur_frame = (crossfade_to_frame + crossfade_progress) % frames_n
        else:
            # Normal playback - output current frame
            output_frames.append(loop_images[cur_frame].copy())

            # Choose next frame
            probs = P[cur_frame]
            if probs.sum() == 0:
                next_frame = (cur_frame + 1) % frames_n
            else:
                probs = probs / probs.sum()
                next_frame = np.random.choice(frames_n, p=probs)

            # Check if this is a jump (non-sequential)
            expected_next = (cur_frame + 1) % frames_n
            if next_frame != expected_next:
                # Start a crossfade
                in_crossfade = True
                crossfade_progress = 0
                crossfade_from_frame = cur_frame
                crossfade_to_frame = next_frame
            else:
                cur_frame = next_frame

    return output_frames


def _extract_block(
    images: list[NDArray[np.uint8]], start: int, length: int
) -> NDArray[np.uint8]:
    """Extract a contiguous block of frames with wraparound."""
    frames_n = len(images)
    block = [images[(start + i) % frames_n] for i in range(length)]
    return np.stack(block, axis=0)


def _graphcut_seam_blend(
    block_a: NDArray[np.uint8],
    block_b: NDArray[np.uint8],
) -> list[NDArray[np.uint8]]:
    """Blend two equal-length frame blocks using a 3D graph cut seam."""
    if maxflow is None:
        raise RuntimeError(
            "PyMaxflow is required for graph-cut blending. "
            "Install with: pip install PyMaxflow"
        )

    if block_a.shape != block_b.shape:
        raise ValueError("Graph-cut blocks must have identical shape")

    if block_a.shape[0] < 2:
        return [block_b[0].copy()]

    a = block_a.astype(np.float32)
    b = block_b.astype(np.float32)
    diff = np.sum((a - b) ** 2, axis=3)

    t_len, height, width = diff.shape
    node_count = t_len * height * width

    g = maxflow.Graph[float](node_count, node_count * 3)
    nodes = g.add_nodes(node_count)

    def idx(t: int, y: int, x: int) -> int:
        return (t * height + y) * width + x

    max_diff = float(np.max(diff))
    force_weight = max(1.0, max_diff) * t_len * height * width

    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                if t == 0:
                    g.add_tedge(node, 0.0, force_weight)
                elif t == t_len - 1:
                    g.add_tedge(node, force_weight, 0.0)

    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                d_here = diff[t, y, x]
                if x + 1 < width:
                    w = d_here + diff[t, y, x + 1]
                    g.add_edge(node, nodes[idx(t, y, x + 1)], w, w)
                if y + 1 < height:
                    w = d_here + diff[t, y + 1, x]
                    g.add_edge(node, nodes[idx(t, y + 1, x)], w, w)
                if t + 1 < t_len:
                    w = d_here + diff[t + 1, y, x]
                    g.add_edge(node, nodes[idx(t + 1, y, x)], w, w)

    g.maxflow()

    out = np.empty_like(a)
    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                if g.get_segment(node) == 0:
                    out[t, y, x] = a[t, y, x]
                else:
                    out[t, y, x] = b[t, y, x]

    return [out[t].astype(np.uint8) for t in range(t_len)]


def generate_graphcut_sequence(
    images: list[NDArray[np.uint8]],
    similarity: NDArray[np.float64],
    num_frames: int,
    start: int = 0,
    end: int | None = None,
    threshold_percentile: float = 10,
    overlap_frames: int = 8,
) -> list[NDArray[np.uint8]]:
    """Generate a sequence with graph-cut seams at Markov jumps."""
    if end is None:
        end = len(images) - 1

    overlap_frames = max(2, overlap_frames)

    loop_images = images[start : end + 1]
    sim_region = similarity[start : end + 1, start : end + 1].copy()
    frames_n = len(loop_images)

    P = build_transition_probabilities(sim_region, threshold_percentile=threshold_percentile)

    output_frames = []
    cur_frame = 0

    while len(output_frames) < num_frames:
        output_frames.append(loop_images[cur_frame].copy())

        probs = P[cur_frame]
        if probs.sum() == 0:
            next_frame = (cur_frame + 1) % frames_n
        else:
            probs = probs / probs.sum()
            next_frame = np.random.choice(frames_n, p=probs)

        expected_next = (cur_frame + 1) % frames_n
        if next_frame != expected_next:
            block_a = _extract_block(loop_images, cur_frame, overlap_frames)
            block_b = _extract_block(loop_images, next_frame, overlap_frames)
            seam_block = _graphcut_seam_blend(block_a, block_b)

            for frame in seam_block[1:]:
                if len(output_frames) >= num_frames:
                    break
                output_frames.append(frame)

            cur_frame = (next_frame + overlap_frames) % frames_n
        else:
            cur_frame = next_frame

    return output_frames[:num_frames]


def _choose_offset(
    costs: NDArray[np.float64],
    offsets: list,
    k: float,
    sigma2: float,
    rng: np.random.Generator,
):
    if len(offsets) == 1:
        return offsets[0]
    denom = max(k * sigma2, 1e-6)
    probs = np.exp(-costs / denom)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        return offsets[int(rng.integers(len(offsets)))]
    probs = probs / probs_sum
    return offsets[int(rng.choice(len(offsets), p=probs))]


def _graphcut_merge_patch(
    out_patch: NDArray[np.uint8],
    in_patch: NDArray[np.uint8],
    filled_patch: NDArray[np.bool_],
    use_grad_cost: bool = True,
) -> NDArray[np.uint8]:
    """Merge a patch into output using a 3D graph-cut seam."""
    if maxflow is None:
        raise RuntimeError(
            "PyMaxflow is required for graph-cut blending. "
            "Install with: pip install PyMaxflow"
        )

    if out_patch.shape != in_patch.shape:
        raise ValueError("Output and input patch shapes must match")

    if not np.any(filled_patch):
        return in_patch.copy()

    t_len, height, width, _ = in_patch.shape

    a = out_patch.astype(np.float32)
    b = in_patch.astype(np.float32)

    # If output is unfilled at a voxel, set A to B so the difference is zero.
    a_masked = a.copy()
    a_masked[~filled_patch] = b[~filled_patch]

    diff = np.sum((a_masked - b) ** 2, axis=3)

    if use_grad_cost:
        grad_a_t = np.zeros_like(diff)
        grad_a_y = np.zeros_like(diff)
        grad_a_x = np.zeros_like(diff)
        grad_b_t = np.zeros_like(diff)
        grad_b_y = np.zeros_like(diff)
        grad_b_x = np.zeros_like(diff)

        grad_a_t[1:] = np.mean(np.abs(a[1:] - a[:-1]), axis=3)
        grad_a_y[:, 1:] = np.mean(np.abs(a[:, 1:] - a[:, :-1]), axis=3)
        grad_a_x[:, :, 1:] = np.mean(np.abs(a[:, :, 1:] - a[:, :, :-1]), axis=3)

        grad_b_t[1:] = np.mean(np.abs(b[1:] - b[:-1]), axis=3)
        grad_b_y[:, 1:] = np.mean(np.abs(b[:, 1:] - b[:, :-1]), axis=3)
        grad_b_x[:, :, 1:] = np.mean(np.abs(b[:, :, 1:] - b[:, :, :-1]), axis=3)

    node_count = t_len * height * width
    g = maxflow.Graph[float](node_count, node_count * 3)
    nodes = g.add_nodes(node_count)

    def idx(t: int, y: int, x: int) -> int:
        return (t * height + y) * width + x

    max_diff = float(np.max(diff))
    force_weight = max(1.0, max_diff) * t_len * height * width

    # Terminal constraints: unfilled voxels must come from B
    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                if not filled_patch[t, y, x]:
                    g.add_tedge(node, 0.0, force_weight)

    # If fully overlapped, force boundary to A and one voxel to B.
    if np.all(filled_patch):
        for t in range(t_len):
            for y in range(height):
                for x in range(width):
                    if (
                        t == 0
                        or t == t_len - 1
                        or y == 0
                        or y == height - 1
                        or x == 0
                        or x == width - 1
                    ):
                        node = nodes[idx(t, y, x)]
                        g.add_tedge(node, force_weight, 0.0)
        center_node = nodes[idx(t_len // 2, height // 2, width // 2)]
        g.add_tedge(center_node, 0.0, force_weight)

    eps = 1e-6
    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                d_here = diff[t, y, x]

                if x + 1 < width:
                    d_next = diff[t, y, x + 1]
                    if use_grad_cost:
                        denom = (
                            grad_a_x[t, y, x]
                            + grad_a_x[t, y, x + 1]
                            + grad_b_x[t, y, x]
                            + grad_b_x[t, y, x + 1]
                            + eps
                        )
                        w = (d_here + d_next) / denom
                    else:
                        w = d_here + d_next
                    g.add_edge(node, nodes[idx(t, y, x + 1)], w, w)

                if y + 1 < height:
                    d_next = diff[t, y + 1, x]
                    if use_grad_cost:
                        denom = (
                            grad_a_y[t, y, x]
                            + grad_a_y[t, y + 1, x]
                            + grad_b_y[t, y, x]
                            + grad_b_y[t, y + 1, x]
                            + eps
                        )
                        w = (d_here + d_next) / denom
                    else:
                        w = d_here + d_next
                    g.add_edge(node, nodes[idx(t, y + 1, x)], w, w)

                if t + 1 < t_len:
                    d_next = diff[t + 1, y, x]
                    if use_grad_cost:
                        denom = (
                            grad_a_t[t, y, x]
                            + grad_a_t[t + 1, y, x]
                            + grad_b_t[t, y, x]
                            + grad_b_t[t + 1, y, x]
                            + eps
                        )
                        w = (d_here + d_next) / denom
                    else:
                        w = d_here + d_next
                    g.add_edge(node, nodes[idx(t + 1, y, x)], w, w)

    g.maxflow()

    out = np.empty_like(a)
    for t in range(t_len):
        for y in range(height):
            for x in range(width):
                node = nodes[idx(t, y, x)]
                if g.get_segment(node) == 0:
                    out[t, y, x] = a[t, y, x]
                else:
                    out[t, y, x] = b[t, y, x]

    return out.astype(np.uint8)


def _fft_cost_volume(
    out_vol: NDArray[np.uint8],
    in_vol: NDArray[np.uint8],
    mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Compute SSD cost volume for all circular offsets via FFT."""
    out_f = out_vol.astype(np.float32)
    in_f = in_vol.astype(np.float32)
    m = mask.astype(np.float32)

    m_out = out_f * m[..., None]
    const = float(np.sum((m_out ** 2)))

    in2 = np.sum(in_f ** 2, axis=3)

    fft_m = np.fft.fftn(m)
    fft_in2 = np.fft.fftn(in2)
    corr_m_in2 = np.fft.ifftn(fft_m * np.conj(fft_in2)).real

    corr_a_in = np.zeros_like(corr_m_in2, dtype=np.float64)
    for c in range(out_f.shape[3]):
        fft_a = np.fft.fftn(m_out[..., c])
        fft_b = np.fft.fftn(in_f[..., c])
        corr_a_in += np.fft.ifftn(fft_a * np.conj(fft_b)).real

    return const + corr_m_in2 - 2.0 * corr_a_in


def graphcut_textures_synthesize(
    images: list[NDArray[np.uint8]],
    num_frames: int,
    method: str = "subpatch",
    iterations: int = 30,
    candidates: int = 200,
    k: float = 0.1,
    subpatch_frames: int = 16,
    subpatch_height: int = 64,
    subpatch_width: int = 64,
    use_grad_cost: bool = True,
    seed: int | None = None,
    spatial_offsets: bool = False,
    search_mode: str = "sample",
    stride_t: int = 1,
    stride_y: int = 4,
    stride_x: int = 4,
) -> list[NDArray[np.uint8]]:
    """Graphcut Textures synthesis (Schödl et al., SIGGRAPH 2003)."""
    if method not in {"random", "entire", "subpatch"}:
        raise ValueError("method must be one of: random, entire, subpatch")
    if search_mode not in {"sample", "grid", "fft"}:
        raise ValueError("search_mode must be 'sample', 'grid', or 'fft'")

    rng = np.random.default_rng(seed)
    input_vol = video_volume(images)
    t_in, height, width, _ = input_vol.shape

    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    out = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    filled = np.zeros((num_frames, height, width), dtype=bool)

    def _wrap_idx(size: int, offset: int, length: int) -> NDArray[np.int64]:
        return (np.arange(length) + offset) % size

    # Tile input to output length for FFT cost volumes.
    in_tiled = np.zeros((num_frames, height, width, 3), dtype=input_vol.dtype)
    for i in range(num_frames):
        in_tiled[i] = input_vol[i % t_in]

    # Initial placement at a random offset.
    dt0 = int(rng.integers(num_frames))
    dy0 = int(rng.integers(height)) if spatial_offsets else 0
    dx0 = int(rng.integers(width)) if spatial_offsets else 0
    t_idx = _wrap_idx(num_frames, dt0, t_in)
    y_idx = _wrap_idx(height, dy0, height)
    x_idx = _wrap_idx(width, dx0, width)
    out[np.ix_(t_idx, y_idx, x_idx)] = input_vol
    filled[np.ix_(t_idx, y_idx, x_idx)] = True

    sigma2 = float(np.var(input_vol.astype(np.float32)))

    for _ in range(max(1, iterations)):
        if method == "random":
            dt = int(rng.integers(num_frames))
            dy = int(rng.integers(height)) if spatial_offsets else 0
            dx = int(rng.integers(width)) if spatial_offsets else 0
        else:
            if search_mode == "grid":
                t_vals = list(range(0, num_frames, max(1, stride_t)))
                y_vals = list(range(0, height, max(1, stride_y))) if spatial_offsets else [0]
                x_vals = list(range(0, width, max(1, stride_x))) if spatial_offsets else [0]
                offsets = [(t, y, x) for t in t_vals for y in y_vals for x in x_vals]
                if len(offsets) > max(1, candidates):
                    offsets = list(rng.choice(offsets, size=max(1, candidates), replace=False))
            elif search_mode == "sample":
                offsets = []
                for _i in range(max(1, candidates)):
                    dt = int(rng.integers(num_frames))
                    dy = int(rng.integers(height)) if spatial_offsets else 0
                    dx = int(rng.integers(width)) if spatial_offsets else 0
                    offsets.append((dt, dy, dx))
            else:
                offsets = []

            costs = np.zeros(len(offsets), dtype=np.float64)

            if method == "subpatch":
                subpatch_frames = max(2, min(subpatch_frames, t_in, num_frames))
                subpatch_height = max(2, min(subpatch_height, height))
                subpatch_width = max(2, min(subpatch_width, width))
                start_out_t = int(rng.integers(num_frames))
                start_out_y = int(rng.integers(height)) if spatial_offsets else 0
                start_out_x = int(rng.integers(width)) if spatial_offsets else 0
                t_out_window = _wrap_idx(num_frames, start_out_t, subpatch_frames)
                y_out_window = _wrap_idx(height, start_out_y, subpatch_height)
                x_out_window = _wrap_idx(width, start_out_x, subpatch_width)

            if search_mode == "fft":
                if method == "entire":
                    mask = filled
                else:
                    mask = np.zeros_like(filled, dtype=bool)
                    mask[np.ix_(t_out_window, y_out_window, x_out_window)] = filled[
                        np.ix_(t_out_window, y_out_window, x_out_window)
                    ]

                if not np.any(mask):
                    dt = int(rng.integers(num_frames))
                    dy = int(rng.integers(height)) if spatial_offsets else 0
                    dx = int(rng.integers(width)) if spatial_offsets else 0
                else:
                    cost_volume = _fft_cost_volume(out, in_tiled, mask)
                    flat_costs = cost_volume.reshape(-1)
                    if spatial_offsets:
                        all_offsets = [
                            (t, y, x)
                            for t in range(num_frames)
                            for y in range(height)
                            for x in range(width)
                        ]
                    else:
                        all_offsets = [(t, 0, 0) for t in range(num_frames)]
                        flat_costs = cost_volume[:, 0, 0]
                    dt, dy, dx = _choose_offset(flat_costs, all_offsets, k, sigma2, rng)
            else:
                for i, (dt, dy, dx) in enumerate(offsets):
                    t_idx = _wrap_idx(num_frames, dt, t_in)
                    y_idx = _wrap_idx(height, dy, height)
                    x_idx = _wrap_idx(width, dx, width)
                    out_patch = out[np.ix_(t_idx, y_idx, x_idx)]
                    filled_patch = filled[np.ix_(t_idx, y_idx, x_idx)]

                    if not np.any(filled_patch):
                        costs[i] = 0.0
                        continue

                    if method == "entire":
                        diff = (
                            out_patch[filled_patch].astype(np.float32)
                            - input_vol[filled_patch].astype(np.float32)
                        )
                        costs[i] = float(np.mean(diff * diff))
                    else:
                        t_in_window = (t_out_window - dt) % t_in
                        y_in_window = (y_out_window - dy) % height
                        x_in_window = (x_out_window - dx) % width
                        out_window = out[np.ix_(t_out_window, y_out_window, x_out_window)]
                        in_window = input_vol[np.ix_(t_in_window, y_in_window, x_in_window)]
                        filled_window = filled[np.ix_(t_out_window, y_out_window, x_out_window)]
                        if not np.any(filled_window):
                            costs[i] = 0.0
                        else:
                            diff = (
                                out_window[filled_window].astype(np.float32)
                                - in_window[filled_window].astype(np.float32)
                            )
                            costs[i] = float(np.mean(diff * diff))

                dt, dy, dx = _choose_offset(costs, offsets, k, sigma2, rng)

        t_idx = _wrap_idx(num_frames, dt, t_in)
        y_idx = _wrap_idx(height, dy, height)
        x_idx = _wrap_idx(width, dx, width)
        out_patch = out[np.ix_(t_idx, y_idx, x_idx)]
        filled_patch = filled[np.ix_(t_idx, y_idx, x_idx)]

        merged_patch = _graphcut_merge_patch(
            out_patch,
            input_vol,
            filled_patch,
            use_grad_cost=use_grad_cost,
        )

        out[np.ix_(t_idx, y_idx, x_idx)] = merged_patch
        filled[np.ix_(t_idx, y_idx, x_idx)] = True

    return [out[t].copy() for t in range(num_frames)]
