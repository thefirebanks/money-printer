# Video Textures

Create infinitely looping video textures from video clips using the algorithm described in [Video Textures](http://cs.colby.edu/courses/F07/cs397/papers/schodl-videoTextures-sig00.pdf) (Schödl et al., SIGGRAPH 2000).

## Installation

Requires Python 3.10+ and [uv](https://github.com/astral-sh/uv).

```bash
cd video_textures
uv sync
```

## Quick Start

Run the demo with the included candle sample:

```bash
uv run video-textures --demo --gif
```

This will:
1. Load the sample candle frames
2. Compute similarity and transition matrices
3. Find the optimal loop
4. Save the loop frames and a GIF to `./output/`

## Usage

### Process your own images

```bash
uv run video-textures --input ./my_frames --output ./output --alpha 0.5 --gif
```

For edge-based similarity (often smoother transitions on repetitive textures):

```bash
uv run video-textures --input ./my_frames --output ./output --alpha 0.5 --edge --gif
```

Full Graphcut Textures synthesis (slower but smoother, requires PyMaxflow):

```bash
uv run video-textures --input ./my_frames --output ./output --duration 8 --fps 30 --graphcut-full --mp4
```

Graphcut Textures with spatial offsets and coarse grid search:

```bash
uv run video-textures --input ./my_frames --output ./output --duration 8 --fps 30 \
  --graphcut-full --graphcut-spatial --graphcut-search grid --graphcut-stride-y 8 --graphcut-stride-x 8 --mp4
```

FFT offset scoring (full cost volume, can be heavy for large videos):

```bash
uv run video-textures --input ./my_frames --output ./output --duration 8 --fps 30 \
  --graphcut-full --graphcut-search fft --graphcut-spatial --mp4
```

### Extract frames from a video file

```bash
uv run video-textures --extract video.mp4 --output ./frames --max-frames 200 --scale 0.5
```

Then process the extracted frames:

```bash
uv run video-textures --input ./frames --output ./output --alpha 0.5 --gif
```

## Options

| Option | Description |
|--------|-------------|
| `--demo` | Run with included candle sample |
| `--input, -i` | Input directory containing image frames |
| `--output, -o` | Output directory (default: `./output`) |
| `--alpha, -a` | Loop size tradeoff parameter (default: 0.5) |
| `--gif` | Create a GIF of the loop (requires ffmpeg) |
| `--fps` | FPS for output GIF (default: 30) |
| `--extract` | Extract frames from video file |
| `--max-frames` | Maximum frames to extract (default: 200) |
| `--scale` | Scale factor when extracting (default: 1.0) |
| `--markov` | Use Markov chain for variation instead of loop repetition |
| `--markov-blend` | Blend Markov chain jumps with crossfades |
| `--markov-graphcut` | Use graph-cut seams at Markov jumps (requires PyMaxflow) |
| `--graphcut-full` | Run full Graphcut Textures synthesis (requires PyMaxflow) |
| `--jump-threshold` | Percentile threshold for Markov jumps (lower = fewer jumps) |
| `--crossfade-frames` | Frames to crossfade during Markov jumps (default: 8) |
| `--graphcut-frames` | Frames in the graph-cut seam block (default: 8) |
| `--graphcut-method` | Graphcut Textures placement method (random, entire, subpatch) |
| `--graphcut-iters` | Graphcut Textures iterations (default: 30) |
| `--graphcut-candidates` | Graphcut Textures candidate offsets (default: 200) |
| `--graphcut-k` | Graphcut Textures randomness k (default: 0.1) |
| `--graphcut-subpatch-frames` | Subpatch frames for Graphcut Textures (default: 16) |
| `--graphcut-subpatch-height` | Subpatch height for Graphcut Textures (default: 64) |
| `--graphcut-subpatch-width` | Subpatch width for Graphcut Textures (default: 64) |
| `--graphcut-no-grad-cost` | Disable gradient-weighted seam cost for Graphcut Textures |
| `--graphcut-spatial` | Allow spatial offsets for Graphcut Textures placement |
| `--graphcut-search` | Offset search mode for Graphcut Textures (sample, grid, fft) |
| `--graphcut-stride-t` | Time stride for grid search (default: 1) |
| `--graphcut-stride-y` | Height stride for grid search (default: 4) |
| `--graphcut-stride-x` | Width stride for grid search (default: 4) |
| `--edge` | Use edge-based similarity instead of raw pixels |
| `--edge-canny-low` | Canny low threshold for edge similarity (default: 50) |
| `--edge-canny-high` | Canny high threshold for edge similarity (default: 150) |
| `--edge-blur` | Gaussian blur kernel size for edge maps (odd, default: 5) |
| `--edge-blur-sigma` | Gaussian blur sigma for edge maps (default: 1.0) |
| `--edge-downscale` | Downscale factor for edge maps (default: 1.0) |

## The Alpha Parameter

The `alpha` parameter controls the tradeoff between loop length and transition smoothness:

- **Large alpha** → Prefers longer loops (may have rougher transitions)
- **Small alpha** → Prefers shorter, smoother loops
- **Typical range**: 0.1 to 1.0, but may vary by orders of magnitude for different videos

The output includes visualization matrices (`similarity.png`, `transition.png`, `score.png`) to help identify good alpha values.

## How It Works

1. **Similarity Metric**: Computes the visual difference between every pair of frames
2. **Transition Difference**: Applies a binomial filter to account for frame dynamics
3. **Loop Finding**: Searches for the optimal start/end frames that maximize loop length while minimizing transition cost
4. **Synthesis**: Extracts the loop frames

## Example Results

The algorithm creates smooth loops from videos with repetitive motion like:
- Candle flames
- Fireplaces
- Water/waves
- Pendulums
- Any periodic or quasi-periodic motion

## Credits

Based on the computational photography course assignment implementing the SIGGRAPH 2000 paper.
