descriptions = {
    # Artificial Neural Networks
    "Artificial Neural Network (ANN)": (
        "A multi-layer feedforward neural network composed of interconnected dense (fully connected) layers and "
        "non-linear activation functions trained via backpropagation. It maps input features through successive linear "
        "transformations and non-linearities to model complex tabular, structured, or continuous relationships. While "
        "flexible and capable of approximating a wide range of functions, deeper dense stacks can require careful "
        "regularization and normalization to avoid overfitting."
    ),

    # Convolutional Neural Networks
    "Convolutional Neural Network (CNN)": (
        "A spatial feature-extraction neural network that applies learnable convolutional kernels, pooling layers, and "
        "parameter sharing across grid-like inputs such as images or multi-channel signals. Local receptive fields allow "
        "the network to detect low-level patterns like edges and textures in early layers and compose them into higher-level "
        "semantic representations in deeper layers. This inductive bias makes CNNs parameter-efficient and translation-aware "
        "compared to fully connected layers on spatial data."
    ),
    "ResNet": (
        "Residual Network; introduces identity skip or shortcut connections that allow signals and gradients to bypass "
        "one or more convolutional layers directly. By learning residual mappings rather than unreferenced transformations "
        "from scratch, ResNet mitigates vanishing and exploding gradients in very deep architectures. This design enables "
        "training networks with dozens or hundreds of layers while maintaining strong optimization stability and accuracy."
    ),
    "DenseNet": (
        "Densely Connected Convolutional Network; connects every layer to every other subsequent layer in a feed-forward "
        "manner by concatenating feature maps along the channel dimension. This encourages explicit feature reuse across "
        "depths, strengthens gradient flow throughout the network, and reduces redundant parameter learning. Because each "
        "layer receives direct access to earlier representations, DenseNet often achieves strong accuracy with relatively "
        "compact per-layer growth rates."
    ),
    "EfficientNet": (
        "A convolutional neural network family that scales network depth, width, and input image resolution together using "
        "a principled compound scaling coefficient. Rather than increasing only one dimension arbitrarily, it balances "
        "capacity across all three axes to match higher-resolution inputs with proportionally deeper and wider feature "
        "extractors. As a result, EfficientNet achieves strong accuracy-to-FLOPs and parameter efficiency across resource "
        "budgets."
    ),
    "MobileNet": (
        "A lightweight convolutional architecture designed for mobile, embedded, and low-latency edge environments by "
        "factorizing standard convolutions into depthwise and pointwise (1x1) operations. Depthwise separable convolutions "
        "apply spatial filtering per channel independently before mixing channels, substantially lowering compute cost and "
        "model size. This structure makes MobileNet well-suited for real-time vision tasks under strict memory and power "
        "constraints."
    ),
    "InceptionNet": (
        "A multi-branch convolutional architecture that processes input feature maps in parallel through multiple filter "
        "sizes—such as 1x1, 3x3, and 5x5 convolutions alongside pooling—within the same module. By concatenating these "
        "parallel branches, the network captures features across multiple spatial scales simultaneously while using 1x1 "
        "bottleneck convolutions to control channel dimensionality and compute cost. It is particularly effective when "
        "objects or salient patterns in an image vary significantly in size."
    ),
    "Xception": (
        "Extreme Inception; replaces traditional multi-branch Inception modules with depthwise separable convolutions "
        "followed by pointwise (1x1) convolutions under a strong hypothesis that cross-channel and spatial correlations "
        "can be decoupled cleanly. By separating spatial filtering from channel projection across nearly all layers, it "
        "makes efficient use of model parameters on large-scale visual datasets. It often matches or surpasses classic "
        "Inception architectures with a cleaner, more uniform block structure."
    ),
    "AlexNet": (
        "A foundational deep convolutional neural network that popularized large-scale deep learning for image "
        "classification by combining ReLU activations, overlapping max-pooling, dropout regularization, and multi-GPU "
        "training. Replacing saturating tanh/sigmoid activations with ReLU accelerated gradient-based training "
        "significantly, while dropout helped curb overfitting in large dense layers. Although newer architectures are deeper "
        "and more parameter-efficient, AlexNet remains a key milestone in modern computer vision."
    ),
    "VGGNet": (
        "A deep, uniform convolutional architecture—most notably VGG-16 and VGG-19—built by stacking small 3x3 "
        "convolutional filters in sequential blocks separated by pooling layers. Stacking multiple 3x3 layers achieves "
        "the same effective receptive field as larger filters while introducing more non-linearities and fewer parameters "
        "than a single wide kernel. Its regular, modular structure is easy to read and adapt, though its fully connected "
        "head makes the overall parameter count relatively large."
    ),
    "GoogLeNet": (
        "The 22-layer convolutional architecture that introduced Inception modules and auxiliary intermediate classifiers "
        "to improve gradient flow and computational efficiency in deep vision models. Bottleneck 1x1 convolutions reduce "
        "dimensionality before heavier spatial convolutions, keeping compute manageable despite substantial depth. "
        "Auxiliary loss branches during training provide additional gradient signals to earlier layers and act as "
        "regularizers."
    ),
    "SqueezeNet": (
        "A compact convolutional architecture built around 'fire modules' that first squeeze input channels with 1x1 "
        "convolutions and then expand them using a mix of 1x1 and 3x3 filters. By reducing the number of channels "
        "fed into 3x3 spatial filters and downsampling late in the network, SqueezeNet keeps spatial feature maps "
        "informative while shrinking model size. It was designed to deliver competitive image classification accuracy with "
        "far fewer parameters and a smaller storage footprint."
    ),
    "ConvNeXt": (
        "A modernized pure-convolutional architecture that updates standard ResNet design choices using principles drawn "
        "from Vision Transformers, such as larger 7x7 depthwise convolutions, inverted bottlenecks, and LayerNorm. It "
        "also refines stage ratios, patchify-style stem downsampling, and GELU activations to bring convolutional "
        "networks up to modern training practices. ConvNeXt provides strong accuracy and scalability while retaining "
        "convolutional inductive biases."
    ),

    # Recurrent Neural Networks
    "Recurrent Neural Network (RNN)": (
        "A sequence-processing neural network that maintains a recurrent hidden state updated step-by-step as it reads "
        "ordered inputs such as time series, signals, or token sequences. At each time step, the current hidden state "
        "combines information from the previous hidden state and the current input, allowing the model to retain temporal "
        "context. However, standard vanilla RNNs often struggle with long-range dependencies due to vanishing or exploding "
        "gradients across long sequences."
    ),
    "Long Short-Term Memory (LSTM)": (
        "A gated recurrent neural network architecture that adds an explicit cell state alongside input, forget, and "
        "output gates to regulate how information is stored, discarded, or exposed over time. The near-linear cell-state "
        "pathway helps preserve gradients across longer sequences than a standard RNN, making it much more effective at "
        "capturing extended temporal dependencies. This makes LSTM a staple for sequential forecasting, biosignals, and "
        "sequence modeling when attention is not used."
    ),
    "Gated Recurrent Unit (GRU)": (
        "A streamlined gated recurrent architecture that merges the cell state and hidden state into a single hidden state "
        "and uses update and reset gates to control information flow. Having fewer gates and parameters than an LSTM "
        "often leads to faster training and lower memory overhead while achieving comparable performance on many sequence "
        "tasks. It is frequently chosen when you want gated temporal modeling with slightly simpler dynamics."
    ),

    # Autoencoder Models
    "Autoencoder (AE)": (
        "An unsupervised neural network composed of an encoder that compresses inputs into a lower-dimensional latent "
        "bottleneck and a decoder that reconstructs the original input from that representation. By minimizing a "
        "reconstruction loss, the bottleneck is encouraged to capture the most salient structure in the data. It is "
        "commonly used for non-linear dimensionality reduction, feature extraction, compression, and anomaly detection via "
        "reconstruction error."
    ),
    "Variational Autoencoder (VAE)": (
        "A probabilistic generative autoencoder that maps inputs to parameters of a latent probability distribution—typically "
        "a diagonal Gaussian mean and variance—rather than a single deterministic point. Using the reparameterization "
        "trick and a KL-divergence regularization term, it learns a smooth, structured latent space from which new "
        "samples can be drawn. This enables both representation learning and probabilistic generation, though samples can "
        "sometimes look smoother or blurrier than GAN outputs."
    ),
    "Denoising Autoencoder (DAE)": (
        "An autoencoder trained to reconstruct clean, uncorrupted inputs from deliberately noisy or masked versions of "
        "the data. Preventing the network from learning a trivial identity mapping forces the bottleneck to extract "
        "robust, invariant underlying features. As a result, DAE representations are often more resilient to input "
        "noise, missingness, or small perturbations."
    ),
    "Sparse Autoencoder (SAE)": (
        "An autoencoder that incorporates a sparsity constraint—such as an L1 penalty on activations or a KL-divergence "
        "sparsity term—so that only a small fraction of hidden units activate for any given input. Even when the "
        "hidden layer is wide or overcomplete, this pressure encourages specialized, disentangled, or part-based "
        "feature detectors. It is useful for interpretable feature learning and sparse representation analysis."
    ),

    # Generative Models
    "Generative Adversarial Network (GAN)": (
        "An adversarial generative framework consisting of a Generator that maps random noise into synthetic data samples "
        "and a Discriminator trained to distinguish real data from generated fakes. Through a minimax game, the "
        "generator improves its synthesis quality to fool the discriminator while the discriminator sharpens its ability "
        "to detect synthetic samples. GANs can produce sharp, realistic outputs, though training requires balancing both "
        "networks to avoid mode collapse or instability."
    ),
    "Conditional GAN (cGAN)": (
        "An extension of the GAN framework that conditions both the generator and discriminator on auxiliary side "
        "information, such as class labels, attributes, or conditioning embeddings. By feeding conditioning signals "
        "alongside noise and data, the model gains targeted control over what kind of sample is generated. This makes "
        "cGAN well-suited for class-conditional synthesis and controlled data generation."
    ),
    "Deep Convolutional GAN (DCGAN)": (
        "A convolutional GAN architecture that replaces pooling layers with strided and transposed convolutions, uses "
        "BatchNorm in most layers, and avoids fully connected hidden layers to stabilize image generation. It also "
        "adopts ReLU/LeakyReLU and tanh activation conventions that became standard in convolutional synthesis models. "
        "DCGAN provides a clean baseline for learning hierarchical visual generators."
    ),
    "Wasserstein GAN (WGAN)": (
        "A GAN variant that replaces standard Jensen-Shannon or log-loss objectives with an approximation of the "
        "Wasserstein (Earth-Mover) distance between real and generated distributions. By enforcing a Lipschitz "
        "constraint on the critic network, WGAN provides smoother gradients even when distributions have disjoint "
        "supports. This improves training stability and gives a loss curve that correlates better with sample quality."
    ),
    "CycleGAN": (
        "An unpaired image-to-image translation framework that trains two generator-discriminator pairs across two "
        "domains alongside a cycle-consistency loss requiring that translating from domain A to B and back to A recovers "
        "the original input. This allows learning cross-domain mappings without needing aligned paired examples from "
        "both domains. It is widely used for style transfer, domain adaptation, and modality translation when paired data "
        "is unavailable."
    ),
    "StyleGAN": (
        "A style-based generative architecture that passes a latent code through a non-linear mapping network into an "
        "intermediate style space and injects style modulation and noise across synthesis layers. Separating coarse, "
        "medium, and fine style controls enables high-resolution generation with fine-grained control over visual "
        "attributes. It is known for high visual fidelity and structured latent-space manipulation."
    ),

    # Transformer-Based Models
    "Transformer": (
        "A sequence architecture built around multi-head self-attention, feed-forward layers, residual connections, and "
        "positional representations that processes tokens in parallel rather than sequentially. Self-attention directly "
        "connects any two positions in a sequence, making it easier to model long-range dependencies than recurrent "
        "layers. Its parallelizability and scalability have made it the dominant backbone across language, vision, and "
        "multimodal tasks."
    ),
    "Vision Transformer (ViT)": (
        "Applies the standard Transformer encoder to images by dividing an image into fixed-size patches, flattening and "
        "linearly projecting each patch into an embedding, and adding positional encodings. Because it relies on global "
        "self-attention across patches rather than local convolutional kernels, it can capture long-range spatial "
        "relationships early. ViT typically performs best with large datasets, strong augmentation, or pre-training."
    ),
    "Swin Transformer": (
        "Hierarchical Vision Transformer; computes self-attention within shifted local windows and merges patches "
        "across stages to build multi-scale feature representations similar to convolutional backbones. Shifting the "
        "window partition between consecutive layers allows cross-window information exchange while keeping attention "
        "computation linear with respect to image size. This makes it effective for high-resolution classification, "
        "object detection, and dense segmentation."
    ),
    "BERT": (
        "Bidirectional Encoder Representations from Transformers; a Transformer encoder architecture pre-trained using "
        "masked language modeling (and next-sentence prediction) so every token attends to both left and right context. "
        "Bidirectional context encoding allows it to build rich contextual token and sequence representations for "
        "downstream tasks. It is widely fine-tuned for classification, sequence labeling, question answering, and semantic "
        "similarity."
    ),
    "GPT": (
        "Generative Pre-trained Transformer; a decoder-only Transformer architecture trained with causal (left-to-right) "
        "autoregressive language modeling to predict the next token given prior context. Causal masking ensures each "
        "position attends only to earlier tokens, aligning pre-training directly with sequential text generation. Scaled "
        "up on broad corpora, GPT architectures support general text completion, reasoning, coding, and instruction "
        "following."
    ),
    "T5": (
        "Text-to-Text Transfer Transformer; an encoder-decoder Transformer that casts diverse natural language tasks—such "
        "as translation, summarization, classification, and QA—into a unified text-in to text-out format. Using task "
        "prefixes and a span-corruption pre-training objective, it lets a single model interface handle many text "
        "problems consistently. Its encoder-decoder structure is especially natural for conditional generation and "
        "transformation tasks."
    ),
    "XLNet": (
        "An autoregressive Transformer pre-trained using permutation language modeling to capture bidirectional context "
        "while avoiding the artificial '[MASK]' tokens used during BERT pre-training. By predicting tokens across "
        "factorized permutations of the sequence order, it models dependencies between unmasked tokens without "
        "pretrain-finetune mask discrepancy. It was designed to combine autoregressive generation strengths with rich "
        "bidirectional context modeling."
    ),
    "RoBERTa": (
        "Robustly Optimized BERT Approach; keeps the BERT encoder architecture while refining the pre-training recipe "
        "through dynamic token masking, larger batch sizes, more training data and steps, and removing the "
        "next-sentence prediction objective. These training adjustments demonstrably improve representation quality and "
        "downstream benchmark performance over the original BERT baseline. It serves as a strong encoder backbone for "
        "classification and token-level NLP tasks."
    ),
    "ALBERT": (
        "A Lite BERT; reduces parameter count compared to standard BERT by factorizing the token embedding matrix into "
        "two smaller projections and sharing parameters across all Transformer layers. Cross-layer parameter sharing keeps "
        "model size compact even at larger hidden widths, though compute per forward pass remains similar to an "
        "equivalent-width network. It is useful when memory footprint or parameter budget is a primary concern."
    ),
    "ELECTRA": (
        "Efficiently Learning an Encoder that Classifies Token Replacements Accurately; pre-trains a discriminator "
        "network to predict whether each token in a corrupted sequence was replaced by a small generator model. Because "
        "the discriminator evaluates every token position rather than only masked tokens, pre-training is more "
        "compute-efficient than masked language modeling alone. The resulting discriminator encoder often transfers "
        "strongly to downstream understanding tasks."
    ),

    # Deep Probabilistic Models
    "Deep Belief Network (DBN)": (
        "A generative probabilistic model built by stacking multiple Restricted Boltzmann Machines (RBMs) into a deep "
        "hierarchy, typically with undirected connections in the top layer and directed top-down connections below. "
        "Historically trained layer-by-layer with contrastive divergence before supervised fine-tuning, it learns "
        "hierarchical latent representations of input distributions. While less common than modern deep networks for "
        "large-scale tasks, it remains a classic probabilistic representation model."
    ),
    "Deep Boltzmann Machine (DBM)": (
        "A deep undirected graphical model composed of multiple layers of stochastic binary or continuous hidden units "
        "where adjacent layers form undirected connections and no intra-layer connections exist. Unlike a DBN's "
        "mostly top-down generative pass, inference in a DBM incorporates both bottom-up and top-down feedback across "
        "layers. Exact inference is intractable, so training relies on approximate variational and sampling methods."
    ),

    # Graph Neural Networks
    "Graph Neural Network (GNN)": (
        "A neural network architecture designed to operate directly on graph-structured data consisting of nodes, edges, "
        "and optional node or edge attributes via iterative message passing. In each layer, nodes aggregate messages "
        "from neighboring nodes and combine them with their current state to update embeddings. This allows GNNs to "
        "perform node classification, link prediction, and graph-level prediction over relational or non-Euclidean data."
    ),
    "Graph Convolutional Network (GCN)": (
        "A graph neural network variant that updates each node's representation by aggregating normalized feature "
        "vectors from itself and its immediate graph neighbors using the graph's adjacency structure. Acting as a "
        "localized first-order spectral/spatial filter on graphs, it smooths and combines local neighborhood signals "
        "across layers. Stacking too many layers can cause over-smoothing, so GCNs are typically kept relatively "
        "shallow."
    ),
    "Graph Attention Network (GAT)": (
        "A graph neural network architecture that computes learned attention weights between each node and its neighbors "
        "during message aggregation instead of using fixed structural weights alone. This lets the model assign higher "
        "importance to more informative neighbors and adaptively weigh edges based on node features. Multi-head "
        "attention further stabilizes learning across heterogeneous or noisy neighborhoods."
    ),
    "GraphSAGE": (
        "Sample and Aggregate; an inductive graph neural network framework that learns parameterized aggregator "
        "functions—such as mean, pooling, or LSTM aggregators—over a fixed-size sample of a node's neighbors. By "
        "learning how to aggregate features rather than memorizing fixed node IDs, it generalizes to unseen nodes and "
        "graphs without retraining from scratch. Fixed neighborhood sampling also helps control compute and memory on "
        "large graphs."
    ),

    # Deep Reinforcement Learning
    "Deep Q-Network (DQN)": (
        "A deep reinforcement learning algorithm that uses a neural network to approximate the action-value function "
        "Q(s, a) for discrete action spaces, combined with an experience replay buffer and a target network. Replay "
        "buffers break correlation between consecutive transitions, while periodic target-network updates stabilize "
        "temporal-difference targets. DQN is suited to environments with discrete actions, though it can overestimate "
        "action values without double-Q refinements."
    ),
    "Deep Deterministic Policy Gradient (DDPG)": (
        "An off-policy actor-critic reinforcement learning algorithm tailored for continuous action spaces that pairs a "
        "deterministic policy actor with a Q-value critic network. The actor outputs continuous actions directly while "
        "the critic evaluates state-action pairs, using target networks and exploration noise to stabilize off-policy "
        "learning. It handles continuous control well but can be sensitive to hyperparameters and reward scaling."
    ),
    "Proximal Policy Optimization (PPO)": (
        "A policy-gradient reinforcement learning algorithm that updates a stochastic policy using a clipped surrogate "
        "objective (or KL penalty) to prevent destructively large policy steps in a single update. It commonly "
        "combines advantage estimation with an actor-critic setup and multiple epochs over collected rollouts. PPO is "
        "widely favored for its balance of stability, sample efficiency, and implementation simplicity across discrete and "
        "continuous tasks."
    ),

    # Computer Vision Models
    "U-Net": (
        "A symmetric encoder-decoder convolutional architecture with skip connections linking matching spatial levels "
        "between the contracting encoder and expanding decoder paths. Originally developed for biomedical image "
        "segmentation, the skip connections recover fine spatial details lost during downsampling while preserving high-level "
        "semantic context. This makes U-Net effective for dense pixel-wise segmentation, especially with moderate dataset "
        "sizes."
    ),
    "U-Net++": (
        "An enhanced U-Net variant that replaces plain direct skip connections with nested, dense convolutional skip "
        "pathways across intermediate semantic levels. These intermediate nodes narrow the semantic gap between encoder "
        "and decoder feature maps before fusion and support deep supervision across depths. It is aimed at improving "
        "boundary precision and segmentation accuracy on fine structures."
    ),
    "DeepLab": (
        "A semantic segmentation architecture family that uses atrous (dilated) convolutions and Atrous Spatial Pyramid "
        "Pooling (ASPP) to expand receptive fields without sacrificing spatial resolution via excessive pooling. Dilated "
        "filters capture multi-scale context while keeping feature maps denser for sharper object boundaries. It is "
        "widely used for scene parsing and multi-class semantic segmentation."
    ),
    "Mask R-CNN": (
        "An instance segmentation architecture that extends Faster R-CNN by adding a parallel convolutional branch "
        "that predicts a binary pixel-level mask for each detected object proposal alongside its class and bounding box. "
        "It uses RoIAlign rather than quantized pooling so spatial alignment between features and input pixels is "
        "preserved accurately. This enables separating and segmenting individual object instances within an image."
    ),
    "YOLO": (
        "You Only Look Once; a single-stage object detection architecture that formulates bounding-box localization and "
        "class probability prediction as a unified dense regression problem over spatial grid cells or anchors in a "
        "single forward pass. By skipping a separate region-proposal stage, YOLO achieves high inference throughput "
        "suitable for real-time detection and video streams. Modern versions trade off speed and accuracy across "
        "multiple model scales."
    ),
}
