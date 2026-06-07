import os
import time
import base64
import io
import logging
import numpy as np
import PIL.Image
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import MobileNet_V3_Small_Weights

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing transforms for PyTorch models
transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Global caches to speed up inference
_gatekeeper = None
_default_tau = 0.68
_trust = None
_vit_pipe = None

# ==============================================================================
# Model Architecture Definitions
# ==============================================================================

def replace_bn_with_gn(module, num_groups: int = 8):
    """Replaces Batch Normalization with Group Normalization."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(
                min(num_groups, child.num_features),
                child.num_features,
                eps=child.eps, affine=child.affine,
            ))
        else:
            replace_bn_with_gn(child, num_groups)
    return module

class LocalGatekeeper(nn.Module):
    """Local gatekeeper model based on MobileNetV3 Small."""
    def __init__(self):
        super().__init__()
        self.model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, 2)
        replace_bn_with_gn(self.model, num_groups=8)

    def forward(self, x):
        return self.model(x)

# ==============================================================================
# Model and Checkpoint Loader (Cached Globally)
# ==============================================================================

def load_system_checkpoint():
    """
    Loads and caches the system checkpoint containing the gatekeeper weights,
    optimal threshold TAU, and trust weights vector.
    """
    global _gatekeeper, _default_tau, _trust
    
    if _gatekeeper is not None:
        return _gatekeeper, _default_tau, _trust
        
    checkpoint_paths = [
        os.path.join("results", "TS_SLI_Deepfake", "gatekeeper_v4_checkpoint.pth"),
        os.path.join("TS_SLI_Deepfake", "gatekeeper_v4_checkpoint.pth"),
        "gatekeeper_v4_checkpoint.pth"
    ]
    
    checkpoint_path = None
    for p in checkpoint_paths:
        if os.path.exists(p):
            checkpoint_path = p
            break
            
    _gatekeeper = LocalGatekeeper()
    _default_tau = 0.68  # Default from training analysis
    # Default initial trust vector matching the training output
    _trust = torch.tensor([1.3803e-07, 9.9995e-01, 2.2884e-07, 5.0666e-05, 6.9102e-09], dtype=torch.float32)
    
    if checkpoint_path:
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        try:
            ckpt = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=True)
            if 'model_state_dict' in ckpt:
                _gatekeeper.load_state_dict(ckpt['model_state_dict'])
                logger.info("Gatekeeper model weights loaded successfully.")
            if 'TAU' in ckpt:
                _default_tau = ckpt['TAU']
            if 'trust' in ckpt:
                saved_trust = ckpt['trust']
                _trust = saved_trust.detach().clone().float().cpu() if isinstance(saved_trust, torch.Tensor) else torch.tensor(saved_trust, dtype=torch.float32)
            logger.info(f"Loaded parameters: TAU={_default_tau:.4f}, Trust Vector={_trust.tolist()}")
        except Exception as e:
            logger.error(f"Error reading checkpoint: {e}. Using defaults.")
    else:
        logger.warning("No checkpoint file found! Running with defaults.")
        
    _gatekeeper = _gatekeeper.to(device)
    _gatekeeper.eval()
    return _gatekeeper, _default_tau, _trust

# Pre-load gatekeeper on module load
try:
    load_system_checkpoint()
except Exception as e:
    logger.error(f"Eager checkpoint load failed: {e}")

# ==============================================================================
# Local Experts
# ==============================================================================

def compute_fft_metrics(pil_img):
    """
    Performs 2D Fast Fourier Transform on the image.
    Returns:
        ratio (float): High-frequency to low-frequency magnitude ratio.
        mag_db_normalized (numpy.ndarray): Grayscale magnitude spectrum for display.
        vote (int): Prediction: 1 (Fake) if ratio > 1.15, else 0 (Real).
    """
    img_gray = np.array(pil_img.convert('L'))
    if img_gray is None or img_gray.size == 0:
        return 0.0, None, -1
        
    f = np.fft.fft2(img_gray)
    f_shift = np.fft.fftshift(f)
    
    mag = np.abs(f_shift)
    mag_db = 20 * np.log(mag + 1e-8)
    
    r, c = img_gray.shape
    cr, cc = r // 2, c // 2
    
    mag_calc = mag_db.copy()
    box_size = 30
    mag_calc[cr - box_size:cr + box_size, cc - box_size:cc + box_size] = 0
    
    ratio = np.mean(mag_calc[cr + 40:, :]) / (np.mean(mag_calc[:cr - 40, :]) + 1e-8)
    
    mag_db_min = np.min(mag_db)
    mag_db_max = np.max(mag_db)
    if mag_db_max > mag_db_min:
        mag_db_normalized = ((mag_db - mag_db_min) / (mag_db_max - mag_db_min) * 255).astype(np.uint8)
    else:
        mag_db_normalized = np.zeros_like(mag_db, dtype=np.uint8)
        
    vote = 1 if ratio > 1.15 else 0
    return float(ratio), mag_db_normalized, vote

def call_vit_expert(pil_img):
    """Loads the ViT Deepfake detector from Hugging Face and predicts."""
    global _vit_pipe
    if _vit_pipe is None:
        try:
            from transformers import pipeline as hf_pipeline
            _vit_pipe = hf_pipeline(
                "image-classification", 
                model="Wvolf/ViT_Deepfake_Detection",
                device=-1  # force CPU to avoid CUDA conflicts in sub-threads
            )
            logger.info("HuggingFace ViT pipeline loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load primary ViT model Wvolf: {e}. Trying fallback...")
            try:
                from transformers import pipeline as hf_pipeline
                _vit_pipe = hf_pipeline(
                    "image-classification",
                    model="prithivMLmods/deepfake-vs-real-image-detection",
                    device=-1
                )
                logger.info("HuggingFace Fallback ViT pipeline loaded.")
            except Exception as fe:
                logger.error(f"Fallback ViT failed: {fe}. ViT expert will be offline.")
                return -1
                
    if _vit_pipe is None:
        return -1
        
    try:
        results = _vit_pipe(pil_img)
        lbl = results[0]["label"].lower()
        return 1 if ("fake" in lbl or "deepfake" in lbl) else 0
    except Exception as e:
        logger.error(f"ViT Expert prediction error: {e}")
        return -1

# ==============================================================================
# API Experts (Gemini & Groq)
# ==============================================================================

def call_groq_expert(pil_img, api_key: str):
    """Queries Llama 3.2 Vision via Groq API."""
    if not api_key:
        return -1
        
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        
        img_api = pil_img.copy()
        img_api.thumbnail((512, 512))
        buf = io.BytesIO()
        img_api.save(buf, format="JPEG")
        img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        response = client.chat.completions.create(
            model="meta-llama/llama-3.2-11b-vision-preview",
            temperature=0,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Is this face image AI-generated or a deepfake? Reply with either 'LABEL: FAKE' or 'LABEL: REAL'."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                ]
            }],
        )
        content = response.choices[0].message.content.upper()
        return 1 if "FAKE" in content else 0
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return -1

def call_gemini_expert(pil_img, api_key: str):
    """Queries Gemini model to run deepfake forensics."""
    if not api_key:
        return -1, "Gemini key not configured."
        
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = (
            "Digital forensics expert examination. Analyze this face image for digital alterations, "
            "blending artifacts, lighting mismatch, and high frequency anomalies. Is it AI-generated? "
            "Reply strictly in this format:\nLABEL: FAKE (or REAL)\nRATIONALE: <one sentence explanation>"
        )
        
        response = model.generate_content([prompt, pil_img])
        text = response.text
        
        vote = 1 if "LABEL: FAKE" in text.upper() else 0
        rationale = "Forensic analysis executed."
        if "RATIONALE:" in text:
            rationale = text.split("RATIONALE:")[-1].strip()
            
        return vote, rationale
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return -1, f"Gemini API error: {str(e)}"

# ==============================================================================
# Master Pipeline Inference
# ==============================================================================

def run_deepfake_inference(pil_img, config_keys=None, tau_override=None, disabled_experts=None):
    """
    Executes the entire TS-SLI v4 cascaded inference pipeline on a PIL image.
    Args:
        pil_img (PIL.Image): Input image.
        config_keys (dict): Optional dict containing 'groq_key' and 'gemini_key'.
        tau_override (float): Optional override for TAU routing threshold.
        disabled_experts (list/set): Names of experts to bypass (e.g. ['ViT', 'Llama', 'Gemini']).
    Returns:
        dict: Detailed forensic report containing predictions, votes, and intermediate results.
    """
    start_time = time.time()
    
    if config_keys is None:
        config_keys = {}
    if disabled_experts is None:
        disabled_experts = set()
    else:
        disabled_experts = set(disabled_experts)
        
    # Get globally cached model and parameters
    gatekeeper, default_tau, trust = load_system_checkpoint()
    tau = tau_override if tau_override is not None else default_tau
    
    # 1. Evaluate Local Gatekeeper (MobileNetV3) - Runs instantly on cached model
    tensor_img = transform(pil_img.convert('RGB')).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = gatekeeper(tensor_img)
        probs = F.softmax(logits, dim=-1)
        prob_fake = float(probs[0, 1].item())
        prob_real = float(probs[0, 0].item())
        
        conf_val = min(abs(prob_fake - 0.40) + 0.5, 1.0)
        gk_pred = 1 if prob_fake >= 0.40 else 0
        
    routed = conf_val < tau
    
    votes = [-1] * 5  # [CNN, FFT, ViT, Llama, Gemini]
    expert_rationale = ""
    
    # Precompute FFT spectrum (always local, takes milliseconds)
    fft_ratio, fft_spec_img, fft_vote = compute_fft_metrics(pil_img)
    
    final_pred = gk_pred
    status = "⚡ Fast-path: Local Gatekeeper (High Confidence)"
    rationale = "Local Gatekeeper handled this prediction using CNN-learned facial features."
    
    if routed:
        status = "🔍 Low Confidence: Routing to Hybrid Forensic Swarm..."
        
        # Agent 0: CNN
        votes[0] = gk_pred
        
        # Agent 1: FFT (Local & Instant)
        votes[1] = fft_vote
        
        # Agent 2: ViT Texture (Bypass if disabled)
        if "ViT" not in disabled_experts:
            votes[2] = call_vit_expert(pil_img)
        else:
            logger.info("ViT Expert is disabled. Skipping.")
            
        # Agent 3: Groq Llama Vision (Bypass if disabled)
        if "Llama" not in disabled_experts:
            groq_key = config_keys.get("groq_key", "")
            votes[3] = call_groq_expert(pil_img, groq_key)
        else:
            logger.info("Llama Vision Expert is disabled. Skipping.")
            
        # Agent 4: Gemini Forensics (Bypass if disabled)
        if "Gemini" not in disabled_experts:
            gemini_key = config_keys.get("gemini_key", "")
            gemini_vote, gemini_rat = call_gemini_expert(pil_img, gemini_key)
            votes[4] = gemini_vote
            if gemini_vote != -1:
                expert_rationale = gemini_rat
        else:
            logger.info("Gemini Expert is disabled. Skipping.")
            
        # Weighted voting logic
        active_indices = [i for i, v in enumerate(votes) if v != -1]
        
        if len(active_indices) > 0:
            active_trusts = [trust[i].item() for i in active_indices]
            sum_trust = sum(active_trusts) + 1e-8
            normalized_trusts = [t / sum_trust for t in active_trusts]
            
            s0 = sum(normalized_trusts[idx] for idx, i in enumerate(active_indices) if votes[i] == 0)
            s1 = sum(normalized_trusts[idx] for idx, i in enumerate(active_indices) if votes[i] == 1)
            
            final_pred = 1 if s1 > s0 else 0
            
            vote_names = ['CNN', 'FFT', 'ViT', 'Llama', 'Gemini']
            votes_str = ", ".join(f"{vote_names[i]} ({'Fake' if votes[i]==1 else 'Real'})" for i in active_indices)
            
            if expert_rationale:
                rationale = f"Swarm consensus reached. Votes: {votes_str}. Forensic Detail: {expert_rationale}"
            else:
                rationale = f"Swarm consensus reached via weighted voting. Votes: {votes_str}."
        else:
            final_pred = gk_pred
            rationale = "Swarm evaluation attempted but all active agents were offline. Defaulting to Local Gatekeeper."

    processing_time = time.time() - start_time
    
    return {
        "prediction": final_pred,
        "is_fake": final_pred == 1,
        "confidence": prob_fake if final_pred == 1 else prob_real,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "routing_confidence": conf_val,
        "tau_threshold": tau,
        "routed": routed,
        "status": status,
        "rationale": rationale,
        "votes": votes,
        "trust_vector": [float(trust[i].item()) for i in range(5)],
        "fft_ratio": fft_ratio,
        "fft_spectrum_img": fft_spec_img,
        "processing_time": processing_time
    }
