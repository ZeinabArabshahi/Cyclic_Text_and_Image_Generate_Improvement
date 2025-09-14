import numpy as np
import random
import torch
from PIL import Image
import os
import time
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import pickle

FLICKR8K_TEST_DIR = kagglehub.dataset_download("adityajn105/flickr8k")
FLICKR8K_IMAGES_DIR = os.path.join(FLICKR8K_TEST_DIR, "Images")
FLICKR8K_CAPTIONS_FILE = os.path.join(FLICKR8K_TEST_DIR, "captions.txt")

# --- 0. Install and Load Models ---
try:
    from transformers import AutoProcessor, BlipForConditionalGeneration
    from diffusers import StableDiffusionPipeline
    from transformers import CLIPProcessor, CLIPModel
    from transformers import AutoModelForCausalLM, AutoTokenizer # For Perplexity
    print("Required models loaded successfully.")
except ImportError:
    print("Please install the required libraries: pip install torch transformers accelerate diffusers pillow numpy tqdm scikit-learn")
    exit()

# Check for GPU and set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load Stable Diffusion model
print("Loading Stable Diffusion")
try:
    stable_diffusion_pipe = StableDiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    stable_diffusion_pipe.to(device)
    # --- Optimization: Torch Compile for Stable Diffusion ---
    if device == "cuda" and hasattr(torch, 'compile'):
        stable_diffusion_pipe.unet = torch.compile(stable_diffusion_pipe.unet, mode="reduce-overhead")
        stable_diffusion_pipe.text_encoder = torch.compile(stable_diffusion_pipe.text_encoder, mode="reduce-overhead")
        stable_diffusion_pipe.vae = torch.compile(stable_diffusion_pipe.vae, mode="reduce-overhead")
    print("Stable Diffusion loaded.")
except Exception as e:
    print(f"Error loading Stable Diffusion: {e}")
    exit()

# Load BLIP model for captioning
print("Loading BLIP model...")
blip_processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
# --- Optimization: Torch Compile for BLIP ---
if device == "cuda" and hasattr(torch, 'compile'):
    blip_model = torch.compile(blip_model, mode="reduce-overhead")
print("BLIP model loaded.")

# Load CLIP model for text and image embeddings (for similarity calculation)
print("Loading CLIP model for text and image embeddings...")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
# --- Optimization: Torch Compile for CLIP ---
if device == "cuda" and hasattr(torch, 'compile'):
    clip_model = torch.compile(clip_model, mode="reduce-overhead")
print("CLIP model loaded.")

# --- Load GPT-2 model for Perplexity calculation ---
print("Loading GPT-2 model for Perplexity calculation...")
perplexity_tokenizer = AutoTokenizer.from_pretrained("gpt2")
perplexity_model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
perplexity_model.eval() # Set the model to evaluation mode
# --- Optimization: Torch Compile for GPT-2 ---
if device == "cuda" and hasattr(torch, 'compile'):
    perplexity_model = torch.compile(perplexity_model, mode="reduce-overhead")
print("GPT-2 model loaded.")

# --- Functions for Models and Embeddings (with autocast added) ---

def generate_image_from_text(text_prompt: str) -> Image.Image:
    """
    Uses Stable Diffusion to generate an image from text.
    """
    with torch.no_grad():
        # --- Optimization ---
        with torch.autocast(device_type='cuda', dtype=torch.float16 if device == "cuda" else torch.float32):
            image = stable_diffusion_pipe(text_prompt).images[0]
    return image

CAPTION_TEMPERATURE = 0.4 # Sampling temperature for caption generation (higher number = more random)
CAPTION_TOP_K = 50 # Sampling from the top K words

def generate_caption_from_image(image_pil: Image.Image) -> str:
    """
    Uses BLIP to generate a caption from an image.
    Uses sampling to make caption generation non-deterministic to produce different captions.
    """
    with torch.no_grad():
        # --- Optimization---
        with torch.autocast(device_type='cuda', dtype=torch.float16 if device == "cuda" else torch.float32):
            inputs = blip_processor(images=image_pil, return_tensors="pt").to(device)
            # --- Change: Added do_sample, temperature, top_k ---
            out = blip_model.generate(
                **inputs,
                do_sample=True,          # Enable sampling
                temperature=CAPTION_TEMPERATURE, # Control randomness
                top_k=CAPTION_TOP_K,        # Restrict sampling
                num_beams=1,                 # Beam search is usually disabled or low in sampling
                max_new_tokens=50            # Maximum caption length
            )
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption

def get_text_embedding_clip(text: str) -> np.ndarray:
    """
    Generates a text embedding with the CLIP Text Encoder.
    """
    with torch.no_grad():
        # --- Optimization ---
        with torch.autocast(device_type='cuda', dtype=torch.float16 if device == "cuda" else torch.float32):
            inputs = clip_processor(text=text, return_tensors="pt", padding=True, truncation=True).to(device)
            text_features = clip_model.get_text_features(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask) # Corrected line
    return text_features.cpu().numpy().flatten()

def get_image_embedding_clip(image_pil: Image.Image) -> np.ndarray:
    """
    Generates an image embedding with the CLIP Vision Encoder.
    """
    with torch.no_grad():
        # --- Optimization ---
        with torch.autocast(device_type='cuda', dtype=torch.float16 if device == "cuda" else torch.float32):
            inputs = clip_processor(images=image_pil, return_tensors="pt").to(device)
            image_features = clip_model.get_image_features(pixel_values=inputs.pixel_values)
    return image_features.cpu().numpy().flatten()

def calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculates the cosine similarity between two vectors.
    """
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return dot_product / (norm_vec1 * norm_vec2)

def calculate_perplexity(text: str) -> float:
    """
    Calculates the perplexity of a text using the GPT-2 language model.
    A lower number is better.
    """
    if not text.strip():
        return 1e6

    inputs = perplexity_tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device) #fixed typo again

    with torch.no_grad():
        # --- Optimization ---
        with torch.autocast(device_type='cuda', dtype=torch.float16 if device == "cuda" else torch.float32):
            outputs = perplexity_model(**inputs, labels=inputs.input_ids)
            loss = outputs.loss
            perplexity = torch.exp(loss).item()
    return perplexity

REFERENCE_QUALITY_TEXTS = [
    "a high quality photo",
    "a beautiful image",
    "a professional photograph",
    "a masterpiece of art"
]
REFERENCE_QUALITY_TEXT_EMBEDDINGS = [get_text_embedding_clip(text) for text in REFERENCE_QUALITY_TEXTS]

def calculate_clip_image_quality(image_pil: Image.Image) -> float:
    """
    Measures the visual quality of an image by calculating the maximum CLIP similarity to high-quality reference texts.
    A higher number is better.
    """
    image_embedding = get_image_embedding_clip(image_pil)
    max_similarity = -1.0
    for ref_embedding in REFERENCE_QUALITY_TEXT_EMBEDDINGS:
        similarity = calculate_cosine_similarity(image_embedding, ref_embedding)
        if similarity > max_similarity:
            max_similarity = similarity
    return max_similarity

# --- Parameters and Helper Functions for Q-Learning ---
ALPHA = 0.1
GAMMA = 0.9

EPSILON = 1.0
EPSILON_DECAY = 0.99
MIN_EPSILON = 0.001

NUM_EPISODES = 200
MAX_STEPS_PER_EPISODE = 10

NUM_STATE_BINS = 40

# --- State Discretization Functions ---
def discretize_similarity(similarity: float) -> int:
    """
    Converts a continuous similarity (CLIP) into a discrete value.
    Similarity range: [-1, 1]
    Output range: [0, NUM_STATE_BINS - 1]
    """
    normalized_similarity = (similarity + 1) / 2 # Scale to [0, 1]
    normalized_similarity = np.clip(normalized_similarity, 0, 0.99) # Ensure the value is in the range [0, 1).

    return int(normalized_similarity * NUM_STATE_BINS)

CLIP_QUALITY_MIN_VAL = 0.0
CLIP_QUALITY_MAX_VAL = 1.0

def discretize_clip_image_quality(clip_quality_score: float) -> int:
    """
    Converts a continuous CLIP image quality score into a discrete value.
    A higher number is better.
    Similarity range: [0, 1]
    Output range: [0, NUM_STATE_BINS - 1]
    """
    normalized_score = (clip_quality_score - CLIP_QUALITY_MIN_VAL) / (CLIP_QUALITY_MAX_VAL - CLIP_QUALITY_MIN_VAL)
    normalized_score = np.clip(normalized_score, 0, 0.99)
    return int(normalized_score * NUM_STATE_BINS)

PERPLEXITY_MIN_VAL = 1.0
PERPLEXITY_MAX_VAL = 1000.0

def discretize_perplexity(perplexity_score: float) -> int:
    """
    Converts a continuous Perplexity score into a discrete value.
    A lower number is better, so we invert it.
    Perplexity range: [1, PERPLEXITY_MAX_VAL]
    Output range: [0, NUM_STATE_BINS - 1]
    """
    normalized_score = (PERPLEXITY_MAX_VAL - perplexity_score) / (PERPLEXITY_MAX_VAL - PERPLEXITY_MIN_VAL)
    normalized_score = np.clip(normalized_score, 0, 0.99)
    return int(normalized_score * NUM_STATE_BINS)

# --- Q-Learning Agent Class ---
class QLearningAgent:
    def __init__(self, actions, alpha, gamma, epsilon, epsilon_decay, min_epsilon, num_state_bins, q_table=None):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.num_state_bins = num_state_bins
        self.q_table = q_table if q_table is not None else {} # (state_tuple, action) -> Q-value

    def get_q_value(self, state_key, action):
        return self.q_table.get((state_key, action), 0.0)

    def choose_action(self, state_key):
        # This method is for training (includes exploration)
        if random.uniform(0, 1) < self.epsilon:
            action = random.choice(self.actions)
        else:
            q_values = [self.get_q_value(state_key, a) for a in self.actions]
            max_q = max(q_values)
            best_actions = [self.actions[i] for i, q in enumerate(q_values) if q == max_q]
            action = random.choice(best_actions)
        return action

    @staticmethod
    def get_best_action_for_inference(state_key, q_table_ref, actions_list):
        """
        This method is used to select an action during model execution (inference).
        """
        q_values_for_state = {}
        for action_option in actions_list:
            q_values_for_state[action_option] = q_table_ref.get((state_key, action_option), 0.0)

        if all(q == 0.0 for q in q_values_for_state.values()):
            return random.choice(actions_list)

        max_q = -float('inf')
        best_actions = []
        for action_option, q_val in q_values_for_state.items():
            if q_val > max_q:
                max_q = q_val
                best_actions = [action_option]
            elif q_val == max_q:
                best_actions.append(action_option)
        return random.choice(best_actions)

    def update_q_table(self, state_key, action, reward, next_state_key):
        current_q = self.get_q_value(state_key, action)
        next_max_q = max([self.get_q_value(next_state_key, a) for a in self.actions])

        new_q = current_q + self.alpha * (reward + self.gamma * next_max_q - current_q)
        self.q_table[(state_key, action)] = new_q

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

# --- Saving and Loading Checkpoints ---

def save_checkpoint(agent: QLearningAgent, episode: int, filepath: str):
    """
    Saves the current state of the Q-Learning agent.
    """
    state = {
        'episode': episode,
        'q_table': agent.q_table,
        'epsilon': agent.epsilon,
    }
    with open(filepath, 'wb') as f:
        pickle.dump(state, f)
    print(f"Checkpoint for episode {episode} successfully saved to '{filepath}'.")

def load_checkpoint(filepath: str):
    """
    Loads the saved state of the Q-Learning agent.
    """
    if not os.path.exists(filepath):
        print(f"Checkpoint file not found at '{filepath}'.")
        return None, None, None
    try:
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
            episode = state['episode']
            q_table = state['q_table']
            epsilon = state['epsilon']
            print(f"Checkpoint from episode {episode} loaded successfully.")
            return episode, q_table, epsilon
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return None, None, None

# --- Flickr8k Data Loading Functions ---

def load_flickr8k_full_data(captions_file_path: str, images_dir: str):
    """
    Loads all of the Flickr8k data from the captions.txt file.
    """
    data = {}
    print(f"Attempting to load full caption file: {captions_file_path}")
    try:
        with open(captions_file_path, 'r', encoding='utf-8') as f:
            header = next(f)
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    image_filename = parts[0]
                    caption = ','.join(parts[1:]).strip()
                    if image_filename not in data:
                        data[image_filename] = []
                    data[image_filename].append(caption)
    except FileNotFoundError:
        print(f"Error: Flickr8k caption file not found at {captions_file_path}. Please set the path.")
        return []
    except Exception as e:
        print(f"Error loading Flickr8k dataset: {e}. Details: {e}")
        return []

    loaded_data = []
    for img_filename, captions in data.items():
        image_full_path = os.path.join(images_dir, img_filename)
        if os.path.exists(image_full_path):
            loaded_data.append((img_filename, captions))

    print(f"Loaded {len(loaded_data)} images and their corresponding captions from the full Flickr8k dataset.")
    return loaded_data

# --- Final Evaluation Function (for both Baseline and Final Comparison) ---

def evaluate_model_on_flickr8k_test_set(flickr8k_test_data):

    print("\n--- Starting final evaluation with the Flickr8k test dataset ---")

    test_image_gen_accuracies = []
    test_caption_gen_accuracies = []

    for img_filename, gt_captions in tqdm(flickr8k_test_data, desc="Evaluating Flickr8k"):
        image_path = os.path.join(FLICKR8K_IMAGES_DIR, img_filename)

        try:
            flickr_image_pil = Image.open(image_path).convert("RGB")
            flickr_image_embedding_clip = get_image_embedding_clip(flickr_image_pil)
        except Exception as e:
            continue

        input_text_for_sd = gt_captions[0]
        sd_generated_image_pil = generate_image_from_text(input_text_for_sd)
        sd_generated_image_embedding = get_image_embedding_clip(sd_generated_image_pil)

        image_gen_accuracy = calculate_cosine_similarity(sd_generated_image_embedding, flickr_image_embedding_clip)
        test_image_gen_accuracies.append(image_gen_accuracy)

        blip_generated_caption = generate_caption_from_image(flickr_image_pil)
        blip_generated_caption_embedding = get_text_embedding_clip(blip_generated_caption)

        max_caption_similarity = 0.0
        for gt_caption_text in gt_captions:
            gt_caption_embedding = get_text_embedding_clip(gt_caption_text)
            sim = calculate_cosine_similarity(blip_generated_caption_embedding, gt_caption_embedding)
            if sim > max_caption_similarity:
                max_caption_similarity = sim

        test_caption_gen_accuracies.append(max_caption_similarity)

    avg_image_accuracy_test = np.mean(test_image_gen_accuracies) if test_image_gen_accuracies else 0.0
    avg_caption_accuracy_test = np.mean(test_caption_gen_accuracies) if test_caption_gen_accuracies else 0.0

    print(f"\n--- Final evaluation results with Flickr8k test dataset ---")
    print(f"Average Image Generation Accuracy (model generated vs original Flickr image): {avg_image_accuracy_test:.4f}")
    print(f"Average Caption Generation Accuracy (Flickr image, BLIP caption vs GT captions): {avg_caption_accuracy_test:.4f}")
    return avg_image_accuracy_test, avg_caption_accuracy_test

# --- Main RL Training Function ---

def run_rl_driven_rotational_cycle_training_with_split_data(start_episode=0, q_table_checkpoint=None, epsilon_checkpoint=None):

    agent = QLearningAgent(
        actions=["generate_image", "generate_caption"],
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=epsilon_checkpoint if epsilon_checkpoint is not None else EPSILON,
        epsilon_decay=EPSILON_DECAY,
        min_epsilon=MIN_EPSILON,
        num_state_bins=NUM_STATE_BINS,
        q_table=q_table_checkpoint
    )

    # Define the path and filename for the Checkpoint
    checkpoint_filepath = "/content/gdrive/MyDrive/model_weight/q_learning_checkpoint.pkl"

    print(f"--- Starting RL agent training for cyclical improvement with {NUM_EPISODES} episodes ---")
    print(f"Starting from episode {start_episode + 1}")

    full_flickr_data = load_flickr8k_full_data(FLICKR8K_CAPTIONS_FILE, FLICKR8K_IMAGES_DIR)

    if not full_flickr_data:
        print("Error: No data loaded from Flickr8k. RL training and evaluation will stop.")
        return None, None, None, None

    training_data_flickr, test_data_flickr = train_test_split(
        full_flickr_data, test_size=0.2, random_state=42
    )
    print(f"Number of RL training samples: {len(training_data_flickr)}")
    print(f"Number of final test samples: {len(test_data_flickr)}")


    output_dir = "/content/gdrive/MyDrive/model_weight/generated_outputs_rl_training"
    os.makedirs(output_dir, exist_ok=True)

    rl_image_accuracy_scores = []
    rl_caption_accuracy_scores = []

    for episode in range(start_episode, NUM_EPISODES):
        print(f"\n===== Episode {episode + 1}/{NUM_EPISODES} =====")

        selected_flickr_image_filename, selected_flickr_captions = random.choice(training_data_flickr)

        selected_flickr_image_path = os.path.join(FLICKR8K_IMAGES_DIR, selected_flickr_image_filename)
        try:
            selected_flickr_image_pil = Image.open(selected_flickr_image_path).convert("RGB")
            selected_flickr_image_embedding = get_image_embedding_clip(selected_flickr_image_pil)
        except Exception as e:
            print(f"Warning: Could not load Flickr image {selected_flickr_image_filename}: {e}. Skipping.")
            continue

        current_text_prompt_str = selected_flickr_captions[0]
        current_text_embedding = get_text_embedding_clip(current_text_prompt_str)

        print(f"[Episode Initial Step]: Generating first image for this episode from Flickr caption: '{current_text_prompt_str}'")
        generated_image_pil = generate_image_from_text(current_text_prompt_str)

        image_path = os.path.join(output_dir, f"episode{episode+1}_start_img.png")
        generated_image_pil.save(image_path)
        print(f"  -> Generated image saved at {image_path}.")

        generated_image_embedding = get_image_embedding_clip(generated_image_pil)

        initial_image_gen_accuracy = calculate_cosine_similarity(generated_image_embedding, selected_flickr_image_embedding)
        rl_image_accuracy_scores.append(initial_image_gen_accuracy)
        print(f"  -> Initial image generation accuracy (generated image vs original Flickr image): {initial_image_gen_accuracy:.4f}")

        current_image_pil = generated_image_pil
        current_image_embedding = generated_image_embedding

        try:
            current_image_quality_score = calculate_clip_image_quality(current_image_pil)
        except Exception as e:
            print(f"Warning: Error calculating CLIP image quality for image: {e}. Quality is set to 0.0.")
            current_image_quality_score = 0.0

        current_caption_perplexity = calculate_perplexity(current_text_prompt_str)

        initial_similarity_text_image = calculate_cosine_similarity(current_text_embedding, current_image_embedding)
        current_state_key = (
            discretize_similarity(initial_similarity_text_image),
            discretize_clip_image_quality(current_image_quality_score),
            discretize_perplexity(current_caption_perplexity)
        )
        print(f"  -> Initial state (text-image similarity: {initial_similarity_text_image:.2f}, image quality: {current_image_quality_score:.2f}, Perplexity: {current_caption_perplexity:.2f}, discretized: {current_state_key})")

        for step in range(MAX_STEPS_PER_EPISODE):
            print(f"\n--- Step {step + 1}/{MAX_STEPS_PER_EPISODE} in episode {episode + 1} ---")

            action = agent.choose_action(current_state_key)

            reward = 0.0
            next_state_key = current_state_key

            if action == "generate_image":
                if current_text_prompt_str and current_text_embedding is not None:
                    print(f"Executing 'generate_image' from text: '{current_text_prompt_str}'")
                    new_image_pil = generate_image_from_text(current_text_prompt_str)
                    new_image_embedding = get_image_embedding_clip(new_image_pil)

                    reward = calculate_cosine_similarity(new_image_embedding, selected_flickr_image_embedding)
                    print(f"  -> Reward for image generation (generated image vs original Flickr image): {reward:.4f}")

                    accuracy_this_step = reward
                    rl_image_accuracy_scores.append(accuracy_this_step)
                    print(f"  -> Image generation accuracy in this step (generated image vs original Flickr image): {accuracy_this_step:.4f}")

                    current_image_pil = new_image_pil
                    current_image_embedding = new_image_embedding

                    image_path = os.path.join(output_dir, f"episode{episode+1}_step{step+1}_img.png")
                    new_image_pil.save(image_path)
                    print(f"  -> Generated image saved at {image_path}.")

                    try:
                        next_image_quality_score = calculate_clip_image_quality(current_image_pil)
                    except Exception as e:
                        print(f"Warning: Error calculating CLIP image quality: {e}. Quality is set to 0.0.")
                        next_image_quality_score = 0.0

                    next_caption_perplexity = calculate_perplexity(current_text_prompt_str)

                    next_similarity_text_image = calculate_cosine_similarity(current_text_embedding, current_image_embedding)
                    next_state_key = (
                        discretize_similarity(next_similarity_text_image),
                        discretize_clip_image_quality(next_image_quality_score),
                        discretize_perplexity(next_caption_perplexity)
                    )
                    print(f"  -> New state (text-image similarity: {next_similarity_text_image:.2f}, image quality: {next_image_quality_score:.2f}, Perplexity: {next_caption_perplexity:.2f}, discretized: {next_state_key})")
                else:
                    print("Error: Cannot generate image. Current text or embedding is not available.")
                    reward = -1.0

            elif action == "generate_caption":
                if current_image_pil and current_image_embedding is not None:
                    print(f"Executing 'generate_caption' from image.")
                    new_caption_str = generate_caption_from_image(current_image_pil)
                    new_caption_embedding = get_text_embedding_clip(new_caption_str)

                    max_caption_similarity_to_gt = 0.0
                    for gt_cap_text in selected_flickr_captions:
                        gt_cap_embedding = get_text_embedding_clip(gt_cap_text)
                        sim = calculate_cosine_similarity(new_caption_embedding, gt_cap_embedding)
                        if sim > max_caption_similarity_to_gt:
                            max_caption_similarity_to_gt = sim
                    reward = max_caption_similarity_to_gt

                    print(f"  -> Reward for caption generation (generated caption vs original Flickr captions): {reward:.4f}")

                    accuracy_this_step = reward
                    rl_caption_accuracy_scores.append(accuracy_this_step)
                    print(f"  -> Caption generation accuracy in this step (generated caption vs original Flickr captions): {accuracy_this_step:.4f}")

                    current_text_prompt_str = new_caption_str
                    current_text_embedding = new_caption_embedding

                    try:
                        next_image_quality_score = calculate_clip_image_quality(current_image_pil)
                    except Exception as e:
                        print(f"Warning: Error calculating CLIP image quality: {e}. Quality is set to 0.0.")
                        next_image_quality_score = 0.0

                    next_caption_perplexity = calculate_perplexity(current_text_prompt_str)

                    next_similarity_text_image = calculate_cosine_similarity(current_text_embedding, current_image_embedding)
                    next_state_key = (
                        discretize_similarity(next_similarity_text_image),
                        discretize_clip_image_quality(next_image_quality_score),
                        discretize_perplexity(next_caption_perplexity)
                    )
                    print(f"  -> New state (text-image similarity: {next_similarity_text_image:.2f}, image quality: {next_image_quality_score:.2f}, Perplexity: {next_caption_perplexity:.2f}, discretized: {next_state_key})")
                else:
                    print("Error: Cannot generate caption. Current image or embedding is not available.")
                    reward = -1.0

            agent.update_q_table(current_state_key, action, reward, next_state_key)

            current_state_key = next_state_key

        agent.decay_epsilon()

        # --- Save checkpoint at the end of each episode ---
        save_checkpoint(agent, episode + 1, checkpoint_filepath)

    print("\n--- RL agent training finished ---")
    print("\nFinal Q-Table (only seen states):")
    for (state, action), q_value in agent.q_table.items():
        print(f"  State: {state}, Action: {action} -> Q: {q_value:.4f}")

    print("\n--- Final Accuracy Results (RL System) ---")
    avg_rl_image_accuracy = np.mean(rl_image_accuracy_scores) if rl_image_accuracy_scores else 0.0
    avg_rl_caption_accuracy = np.mean(rl_caption_accuracy_scores) if rl_caption_accuracy_scores else 0.0
    print(f"Average Image Generation Accuracy (generated image vs original Flickr image in RL): {avg_rl_image_accuracy:.4f}")
    print(f"Average Caption Generation Accuracy (generated caption vs original Flickr captions in RL): {avg_rl_caption_accuracy:.4f}")

    return test_data_flickr, avg_rl_image_accuracy, avg_rl_caption_accuracy, agent.q_table

# --- Function to run the trained model (Inference) ---
def run_rl_inference_cycle(
    q_table_trained: dict,
    initial_input_type: str,
    initial_value,
    target_output_type: str,
    num_roundtrips: int = 5,
    original_text_for_comparison: str = None,
    original_image_for_comparison_pil: Image.Image = None
):
    """
    Runs the trained RL model for cyclical content generation.
    """
    print("\n" + "="*80)
    print("--- Starting Trained RL Model Execution (Inference) ---")
    print(f"Initial Input: Type='{initial_input_type}', Value='{initial_value if initial_input_type == 'text' else 'Image'}'")
    print(f"Expected Final Output: '{target_output_type}'")
    print(f"Maximum number of roundtrips: {num_roundtrips}")
    print("="*80 + "\n")

    current_text_prompt_str = ""
    current_text_embedding = None
    current_image_pil = None
    current_image_embedding = None

    all_actions = ["generate_image", "generate_caption"]

    if initial_input_type == "text":
        current_text_prompt_str = initial_value
        current_text_embedding = get_text_embedding_clip(initial_value)
        current_image_pil = None
        current_image_embedding = None
        print(f"Starting with text: '{current_text_prompt_str}'")

    elif initial_input_type == "image":
        current_image_pil = initial_value
        current_image_embedding = get_image_embedding_clip(initial_value)
        current_text_prompt_str = ""
        current_text_embedding = None
        print("Starting with input image.")

    else:
        print("Error: Invalid initial input type. Must be 'text' or 'image'.")
        return None

    final_output = None
    last_action_taken = "none"

    inference_agent_instance = QLearningAgent(
        actions=["generate_image", "generate_caption"],
        alpha=0.0, gamma=0.0, epsilon=0.0, epsilon_decay=1.0, min_epsilon=0.0, num_state_bins=NUM_STATE_BINS
    )

    for i in range(num_roundtrips):
        print(f"\n--- Roundtrip {i + 1}/{num_roundtrips} ---")

        chosen_action = None

        if i == 0:
            if initial_input_type == "text":
                chosen_action = "generate_image"
            elif initial_input_type == "image":
                chosen_action = "generate_caption"
            print(f"Forced decision (first step): action '{chosen_action}'")
        else:
            if current_text_embedding is None or current_image_embedding is None:
                print("Error: One of the text or image embeddings is not available to calculate the state. Ending cycle.")
                break

            current_similarity_text_image = calculate_cosine_similarity(current_text_embedding, current_image_embedding)

            try:
                current_image_quality_score = calculate_clip_image_quality(current_image_pil) if current_image_pil else 0.0
            except Exception as e:
                current_image_quality_score = 0.0

            current_caption_perplexity = calculate_perplexity(current_text_prompt_str)

            current_state_key = (
                discretize_similarity(current_similarity_text_image),
                discretize_clip_image_quality(current_image_quality_score),
                discretize_perplexity(current_caption_perplexity)
            )
            print(f"Current state: (text-image similarity: {current_similarity_text_image:.2f}, image quality: {current_image_quality_score:.2f}, Perplexity: {current_caption_perplexity:.2f}, discretized: {current_state_key})")

            chosen_action = QLearningAgent.get_best_action_for_inference(current_state_key, q_table_trained, all_actions)
            print(f"Agent's decision: action '{chosen_action}'")


        if chosen_action == "generate_image":
            if current_text_prompt_str and current_text_embedding is not None:
                generated_image_pil = generate_image_from_text(current_text_prompt_str)
                generated_image_embedding = get_image_embedding_clip(generated_image_pil)
                current_image_pil = generated_image_pil
                current_image_embedding = generated_image_embedding
                print(f"  -> A new image was generated from the text '{current_text_prompt_str}'.")
                output_inference_dir = "generated_outputs_inference"
                os.makedirs(output_inference_dir, exist_ok=True)
                image_path = os.path.join(output_inference_dir, f"inference_round{i+1}_img.png")
                generated_image_pil.save(image_path)
                print(f"  -> Image saved at {image_path}.")
                last_action_taken = "generate_image"

            else:
                print("Error: Text for image generation is not available. Ending cycle.")
                break

        elif chosen_action == "generate_caption":
            if current_image_pil and current_image_embedding is not None:
                generated_caption_str = generate_caption_from_image(current_image_pil)
                generated_caption_embedding = get_text_embedding_clip(generated_caption_str)
                current_text_prompt_str = generated_caption_str
                current_text_embedding = generated_caption_embedding
                print(f"  -> A new caption was generated from the image: '{current_text_prompt_str}'")
                last_action_taken = "generate_caption"
            else:
                print("Error: Image for caption generation is not available. Ending cycle.")
                break

        if i == num_roundtrips - 1:
            if target_output_type == "image" and last_action_taken == "generate_image":
                final_output = current_image_pil
                print(f"\n--- Final Output: Image ---")
                final_output_path = os.path.join(output_inference_dir, "final_output_image.png")
                final_output.save(final_output_path)
                print(f"Final image saved at {final_output_path}.")
                break
            elif target_output_type == "caption" and last_action_taken == "generate_caption":
                final_output = current_text_prompt_str
                print(f"\n--- Final Output: Caption ---")
                print(f"Final caption: '{final_output}'")
                break
            else:
                print(f"\nWarning: Did not reach the expected output on the final roundtrip. Last action was '{last_action_taken}', expected '{target_output_type}'.")

    if final_output is None:
        if target_output_type == "image" and current_image_pil:
            final_output = current_image_pil
            print(f"\n--- Final Output (based on last available state): Image ---")
            final_output_path = os.path.join(output_inference_dir, "final_output_image_fallback.png")
            final_output.save(final_output_path)
            print(f"Final image (fallback) saved at {final_output_path}.")
        elif target_output_type == "caption" and current_text_prompt_str:
            final_output = current_text_prompt_str
            print(f"\n--- Final Output (based on last available state): Caption ---")
            print(f"Final caption: '{final_output}'")
        else:
            print("\nError: Could not generate the expected final output within the specified number of roundtrips.")

    print("\n--- End of Trained RL Model Execution ---")
    return final_output

# --- Main Execution ---
if __name__ == "__main__":

    # --- Load or Start Training from Scratch ---
    checkpoint_filepath = "/content/gdrive/MyDrive/model_weight/q_learning_checkpoint.pkl"
    start_episode, q_table_from_checkpoint, epsilon_from_checkpoint = load_checkpoint(checkpoint_filepath)

    if q_table_from_checkpoint is not None:
        print("Training continues from the last checkpoint.")
        start_episode = start_episode
        final_test_data_from_training, avg_rl_image_accuracy_final, avg_rl_caption_accuracy_final, final_q_table = \
            run_rl_driven_rotational_cycle_training_with_split_data(
                start_episode=start_episode,
                q_table_checkpoint=q_table_from_checkpoint,
                epsilon_checkpoint=epsilon_from_checkpoint
            )
    else:
        print("Checkpoint file not found. Training will start from scratch.")
        final_test_data_from_training, avg_rl_image_accuracy_final, avg_rl_caption_accuracy_final, final_q_table = \
            run_rl_driven_rotational_cycle_training_with_split_data()

    print("\n\n--- Starting Final Model Performance Evaluation on the Flickr8k Test Dataset ---")

    if final_test_data_from_training is not None and final_test_data_from_training:
        num_evaluation_samples = 10
        subset_for_evaluation = random.sample(final_test_data_from_training,
                                               min(num_evaluation_samples, len(final_test_data_from_training)))

        print(f"Evaluating on {len(subset_for_evaluation)} samples from the Flickr8k test dataset.")

        avg_test_image_accuracy, avg_test_caption_accuracy = \
            evaluate_model_on_flickr8k_test_set(subset_for_evaluation)

        print("\n\n--- Final Summary: Comparison of RL Training Accuracy and Flickr8k Test Accuracy ---")
        print(f"Average Image Generation Accuracy (generated image vs original Flickr image in RL): {avg_rl_image_accuracy_final:.4f}")
        print(f"Average Image Generation Accuracy (generated image vs original Flickr image in final test): {avg_test_image_accuracy:.4f}")
        print("-" * 50)
        print(f"Average Caption Generation Accuracy (generated caption vs original Flickr captions in RL): {avg_rl_caption_accuracy_final:.4f}")
        print(f"Average Caption Generation Accuracy (generated caption vs original Flickr captions in final test): {avg_test_caption_accuracy:.4f}")

    else:
        print("\nFinal evaluation with Flickr8k test dataset was not performed due to no data in the test set (or training error).")