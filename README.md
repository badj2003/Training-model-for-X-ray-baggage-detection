# X-ray Baggage Image Retrieval

This Python project searches baggage X-ray scans using natural-language queries. It uses pretrained CLIP to encode text and whole images, FAISS to rank images by cosine similarity, and Matplotlib to display the five closest matches. The built-in queries cover knives in bags, liquid containers or bottles, and battery packs or electronic devices.

## Project structure

| Path | Contents |
| --- | --- |
| `script.py` | Loads CLIP, builds the image index, runs the example queries, and displays the results. |
| `images/` | Contains the 6,181 X-ray images searched by the script. |
| `archive/` | Contains the Roboflow dataset configuration, training labels, and validation and test images and labels. |
| `groundtruth_*.txt` | Stores the top 20 image paths for each query. The script rewrites these files on each run. |

## Run locally

Open PowerShell in the project root and run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy faiss-cpu Pillow matplotlib "transformers==4.53.2"
.\.venv\Scripts\python.exe script.py
```

The first run downloads the `openai/clip-vit-base-patch32` model. The script uses a CUDA GPU when PyTorch detects one and falls back to the CPU otherwise. It rebuilds the image index on each run. Close each results window to continue to the next query.

## Interpret the results

Each score describes how closely the entire scan matches the query. The script computes `Precision@5` and `Recall@5` using the top 20 images from the same ranking as its reference. These metrics measure overlap within that ranking. An independent accuracy evaluation requires manually verified relevance labels.

## Dataset attribution

The images and annotations come from **X-ray baggage detection, version 1 (prohibited_items)**, published by `malek-mhnrl` on Roboflow Universe under **CC BY 4.0**. The images used by the script are stored in `images/`, with the remaining dataset files in `archive/`. The original export notes are in `archive/README.dataset.txt` and `archive/README.roboflow.txt`. [Roboflow dataset](https://universe.roboflow.com/malek-mhnrl/x-ray-baggage-detection/dataset/1) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
