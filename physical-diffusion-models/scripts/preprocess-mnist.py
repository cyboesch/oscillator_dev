from pathlib import Path

import jax
import jax.numpy as jnp
import jax.image
import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np

import matplotlib.pyplot as plt
import os

print("GPUs:", tf.config.list_physical_devices('GPU'))

def load_and_preprocess_mnist(labels=None, resolution=(8, 8), step=1):
    """Load and preprocess MNIST dataset for specified labels and resolution.
    
    Args:
        labels: List/tuple of integer labels to include, or None for all labels
        resolution: Tuple of (height, width) for output image size
        
    Returns:
        Tuple of (images_array, labels_array) as JAX arrays
    """
    # Build and prepare the MNIST dataset using tensorflow_datasets
    ds_builder = tfds.builder("mnist")
    ds_builder.download_and_prepare()
    
    # Load the training split as supervised (image, label) pairs
    ds = ds_builder.as_dataset(split="train", as_supervised=True)
    
    # Filter for specific labels if provided
    if labels is not None:
        if not isinstance(labels, (list, tuple)):
            labels = [labels]  # Convert single label to list
        ds = ds.filter(lambda _, label: tf.reduce_any([tf.equal(label, l) for l in labels]))
        
    # Add step=10 to take every 10th image
    ds = ds.enumerate().filter(lambda idx, _: idx % step == 0).map(lambda _, x: x)
    
    images_list = []
    labels_list = []
    
    # Iterate over the dataset. Each image is originally 28x28x1
    for image, label in tfds.as_numpy(ds):
        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Convert to a JAX array
        image_jax = jnp.array(image)
        
        # Resize to target resolution. Preserve the channel dimension
        resized = jax.image.resize(image_jax, shape=(*resolution, image_jax.shape[-1]), method='linear')
        
        images_list.append(resized)
        labels_list.append(label)
    
    # Stack the images and labels into arrays
    images_array = jnp.stack(images_list)
    labels_array = jnp.array(labels_list)
    
    return images_array, labels_array


def balance_classes(images, labels_array, seed=42):
    """Balance the dataset so each class has equal number of samples.
    
    Args:
        images: Array of images
        labels_array: Array of labels
        seed: Random seed for reproducibility when subsampling
        
    Returns:
        Tuple of (balanced_images, balanced_labels) as JAX arrays
    """
    unique_labels = np.unique(labels_array)
    
    # Count samples per class
    counts = {label: np.sum(labels_array == label) for label in unique_labels}
    min_count = min(counts.values())
    
    print(f"Class counts before balancing: {counts}")
    print(f"Balancing to {min_count} samples per class")
    
    # Set random seed for reproducibility
    rng = np.random.default_rng(seed)
    
    balanced_images = []
    balanced_labels = []
    
    for label in unique_labels:
        # Get indices for this class
        indices = np.where(labels_array == label)[0]
        # Randomly select min_count samples
        selected_indices = rng.choice(indices, size=min_count, replace=False)
        balanced_images.append(images[selected_indices])
        balanced_labels.append(labels_array[selected_indices])
    
    # Concatenate and shuffle
    balanced_images = jnp.concatenate(balanced_images, axis=0)
    balanced_labels = jnp.concatenate(balanced_labels, axis=0)
    
    # Shuffle the combined dataset
    shuffle_indices = rng.permutation(len(balanced_labels))
    balanced_images = balanced_images[shuffle_indices]
    balanced_labels = balanced_labels[shuffle_indices]
    
    print(f"Final balanced dataset size: {len(balanced_labels)}")
    
    return balanced_images, balanced_labels


# %%
labels = [0, 1]  # Paper dataset; must match physical_diffusion_model_MNIST.py.
resolution = (28,28)
step = 1
balanced = True  # Set to True to balance classes, False to keep original distribution

images, labels_array = load_and_preprocess_mnist(labels=labels, resolution=resolution, step=step)

# Balance the dataset if requested
if balanced:
    images, labels_array = balance_classes(images, labels_array)

# Plot a few examples
num_examples = 10  # number of examples to display
fig, axes = plt.subplots(1, num_examples, figsize=(15, 2))

for i in range(num_examples):
    # Remove channel dimension if it exists (i.e., converting 8x8x1 to 8x8)
    img = images[i]
    if img.shape[-1] == 1:
        img = img.squeeze(-1)
    
    axes[i].imshow(np.array(img), cmap='gray')
    axes[i].axis('off')
    axes[i].set_title(f"Label: {labels_array[i]}")

plt.tight_layout()
# plt.show()

# %%
specifics = f"labels_{labels}_resolution_{resolution}_balanced_{balanced}"

# Create the target directory if it doesn't exist.
PROJECT_DIRECTORY: Path = Path(__file__).parent.parent.absolute()
DATA_DIRECTORY: Path = PROJECT_DIRECTORY / "data" 
DATA_DIRECTORY.mkdir(exist_ok=True)

MNIST_DIRECTORY: Path = DATA_DIRECTORY / "MNIST"
MNIST_DIRECTORY.mkdir(exist_ok=True)

# Save the flattened jnp.array as a .npy file.
save_path: Path = MNIST_DIRECTORY / f"mnist_{specifics}.npy"
np.save(save_path, np.array(images.reshape(images.shape[0], -1)))  # Convert to numpy array for saving

print(f"Saved preprocessed data to: {str(save_path)}")

# %%


# %%
