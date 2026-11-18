import os
import torch
import numpy as np
import faiss
from PIL import Image
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel


def l2_normalize(x: np.ndarray):
    # Normalize vectors to unit length.  
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build_image_embeddings(model, processor, dataset_dir, device):
    image_paths = [
        os.path.join(dataset_dir, f)
        for f in os.listdir(dataset_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    embeddings = []
    print(f"[INFO] Found {len(image_paths)} images in {dataset_dir}")

    for path in image_paths:
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[WARNING] Cannot open {path}: {e}")
            continue

        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)

        embeddings.append(emb.cpu().numpy())

    embeddings = np.vstack(embeddings).astype("float32")
    embeddings = l2_normalize(embeddings)

    print("[INFO] Image embeddings generated successfully.")
    return image_paths, embeddings


def visualize_results(query, scores, indices, image_paths, topk=5):
    plt.figure(figsize=(3 * topk, 4))
    for i, (idx, score) in enumerate(zip(indices, scores)):
        img = Image.open(image_paths[idx]).convert("RGB")
        plt.subplot(1, topk, i + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"{score:.3f}")
    plt.suptitle(f"Query: {query}")
    plt.show()


def retrieve_and_visualize(query, model, processor, index, image_paths, device, topk=5):
    inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        text_emb = model.get_text_features(**inputs)
        text_emb = text_emb / text_emb.norm(p=2, dim=-1, keepdim=True)

    text_emb_np = text_emb.cpu().numpy().astype("float32")
    D, I = index.search(text_emb_np, topk)

    print(f"\n[RESULTS for query: '{query}']")
    for rank, (idx, score) in enumerate(zip(I[0], D[0]), start=1):
        print(f"{rank}. {os.path.basename(image_paths[idx])} (Score: {score:.3f})")

    scores = D[0]
    indices = I[0]
    visualize_results(query, D[0], I[0], image_paths, topk=topk)

    return scores, indices

def generate_ground_truth_for_query(query, model, processor, index, image_paths, device, topn=20):
    inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        t_emb = model.get_text_features(**inputs)
        t_emb = t_emb / t_emb.norm(p=2, dim=-1, keepdim=True)

    t_emb_np = t_emb.cpu().numpy().astype("float32")

    D, I = index.search(t_emb_np, topn)

    gt_list = [image_paths[i] for i in I[0]]

    print("[AUTO-GT] Generated", len(gt_list), "ground truth images for:", query)
    return gt_list


def precision_at_k(retrieved, ground_truth_list, k):
    retrieved_k = retrieved[:k]
    correct = sum(1 for x in retrieved_k if x in ground_truth_list)
    return correct / k

def recall_at_k(retrieved, ground_truth_list, k):
    retrieved_k = retrieved[:k]
    if len(ground_truth_list) == 0:
        return 0
    correct = sum(1 for x in retrieved_k if x in ground_truth_list)
    return correct / len(ground_truth_list)

def average_cosine(scores):
    return float(np.mean(scores))


def main():
    dataset_dir = "images" 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CLIP model  
    print("[INFO] Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    print("[INFO] Model loaded successfully.")
  
    image_paths, image_embs = build_image_embeddings(model, processor, dataset_dir, device)

    # Build FAISS index  
    dim = image_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(image_embs)
    print(f"[INFO] FAISS index built with {index.ntotal} vectors (dim={dim})")

    # Run sample queries  
    queries = [
        "knife inside a bag",
        "liquid container or bottle",
        "battery pack or electronic device"
    ]

    all_evaluations = {}
    all_ground_truth = {}

    for q in queries:
        print("\n====================================")
        print(f"[RESULTS for query: '{q}']")

        D, I = retrieve_and_visualize(q, model, processor, index, image_paths, device, topk=5)
        retrieved_paths = [image_paths[i] for i in I]
        retrieved_scores = D.tolist()

        ground_truth = generate_ground_truth_for_query(q, model, processor, index, image_paths, device, topn=20)
        all_ground_truth[q] = ground_truth 

        save_path = f"groundtruth_{q.replace(' ', '_')}.txt"
        with open(save_path, "w") as f:
            f.write("\n".join(ground_truth))
        print(f"[INFO] Ground truth saved to: {save_path}")

        p5 = precision_at_k(retrieved_paths, ground_truth, k=5)
        r5 = recall_at_k(retrieved_paths, ground_truth, k=5)
        avg_sim = average_cosine(retrieved_scores[:5])

        all_evaluations[q] = {
            "Precision@5": p5,
            "Recall@5": r5,
            "AverageSimilarity": avg_sim
        }

        print(f"\nEvaluation for '{q}':")
        print(f"Precision@5: {p5:.2f}")
        print(f"Recall@5: {r5:.2f}")
        print(f"Avg Cosine Similarity: {avg_sim:.3f}")

    print("\n\n===========================")
    print(" FINAL EVALUATION SUMMARY")
    print("===========================\n")

    total_p = []
    total_r = []
    total_sim = []

    for q, eval_res in all_evaluations.items():
        print(f"Query: {q}")
        print(f" Precision@5: {eval_res['Precision@5']:.2f}")
        print(f" Recall@5: {eval_res['Recall@5']:.2f}")
        print(f" Avg Similarity: {eval_res['AverageSimilarity']:.3f}\n")

        total_p.append(eval_res["Precision@5"])
        total_r.append(eval_res["Recall@5"])
        total_sim.append(eval_res["AverageSimilarity"])

    # Averages
    # print("Overall Performance:")
    # print(f" Average Precision@5 = {np.mean(total_p):.3f}")
    # print(f" Average Recall@5    = {np.mean(total_r):.3f}")
    # print(f" Average Similarity  = {np.mean(total_sim):.3f}")


if __name__ == "__main__":
    main()
