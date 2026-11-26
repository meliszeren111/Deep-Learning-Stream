import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neural_network import MLPRegressor, MLPClassifier

from data.model_catalogue import MODEL_CATALOGUE
from data.model_descriptions import descriptions


class TabularMLP(nn.Module):
    def __init__(self, in_features=32, hidden_dims=(128, 64), out_features=2, dropout=0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.ndim > 2:
            x = x.flatten(1)
        return self.net(x)


class ResNetBlock(nn.Module):
    def __init__(self, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = nn.Sequential()
        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class VisionCNNBackbone(nn.Module):
    def __init__(self, variant="CNN", in_channels=3, num_classes=2, dropout=0.2):
        super().__init__()
        self.variant = variant
        if variant == "DenseNet":
            self.c1 = nn.Conv2d(in_channels, 32, 3, padding=1)
            self.c2 = nn.Conv2d(in_channels + 32, 32, 3, padding=1)
            self.c3 = nn.Conv2d(in_channels + 64, 64, 3, padding=1)
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, num_classes))
        elif variant == "InceptionNet" or variant == "GoogLeNet":
            self.b1 = nn.Conv2d(in_channels, 16, 1)
            self.b3 = nn.Sequential(nn.Conv2d(in_channels, 16, 1), nn.Conv2d(16, 24, 3, padding=1))
            self.b5 = nn.Sequential(nn.Conv2d(in_channels, 8, 1), nn.Conv2d(8, 16, 5, padding=2))
            self.pool = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(in_channels, 8, 1))
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, num_classes))
        elif variant in ("MobileNet", "Xception", "SqueezeNet"):
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, padding=1, groups=1),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1, groups=32),
                nn.Conv2d(32, 64, 1),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )
        elif variant == "ResNet":
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                ResNetBlock(64, stride=1),
                ResNetBlock(64, stride=2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )
        else:
            # CNN, EfficientNet, AlexNet, VGGNet, ConvNeXt
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes)
            )

    def forward(self, x):
        if x.ndim == 2:
            side = max(1, int(x.shape[1] ** 0.5))
            needed = side * side
            if x.shape[1] < needed:
                x = F.pad(x, (0, needed - x.shape[1]))
            else:
                x = x[:, :needed]
            x = x.view(x.shape[0], 1, side, side).repeat(1, 3, 1, 1)
        elif x.ndim == 3:
            x = x.unsqueeze(1)

        if self.variant == "DenseNet":
            f1 = F.relu(self.c1(x))
            f2 = F.relu(self.c2(torch.cat([x, f1], dim=1)))
            f3 = F.relu(self.c3(torch.cat([x, f1, f2], dim=1)))
            return self.head(f3)
        if self.variant in ("InceptionNet", "GoogLeNet"):
            out = torch.cat([self.b1(x), self.b3(x), self.b5(x), self.pool(x)], dim=1)
            return self.head(out)
        return self.features(x)


class SequenceRecurrentNet(nn.Module):
    def __init__(self, cell_type="LSTM", input_size=16, hidden_size=64, num_layers=1, out_features=2, dropout=0.2):
        super().__init__()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if cell_type == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        elif cell_type == "LSTM":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        else:
            self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, out_features))

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


class AutoencoderFamilyNet(nn.Module):
    def __init__(self, variant="AE", input_dim=32, latent_dim=16):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim * (2 if variant == "VAE" else 1))
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        flat = x.flatten(1)
        src = flat + 0.1 * torch.randn_like(flat) if self.variant == "DAE" else flat
        h = self.encoder(src)
        if self.variant == "VAE":
            mu, logvar = h.chunk(2, dim=-1)
            z = self.reparameterize(mu, logvar)
            recon = self.decoder(z)
            return recon, mu, logvar
        recon = self.decoder(h)
        if self.variant == "SAE":
            return recon, h
        return recon


class GenerativeAdversarialNet(nn.Module):
    def __init__(self, variant="GAN", latent_dim=32, out_dim=32, num_classes=2):
        super().__init__()
        self.variant = variant
        cond_dim = num_classes if variant == "cGAN" else 0
        self.generator = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, out_dim),
            nn.Tanh()
        )
        self.discriminator = nn.Sequential(
            nn.Linear(out_dim + cond_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)
        )
        if variant == "CycleGAN":
            self.reverse_generator = nn.Sequential(
                nn.Linear(out_dim, 64),
                nn.LeakyReLU(0.2),
                nn.Linear(64, out_dim),
                nn.Tanh()
            )
            self.reverse_discriminator = nn.Sequential(
                nn.Linear(out_dim, 64),
                nn.LeakyReLU(0.2),
                nn.Linear(64, 1)
            )

    def forward(self, z, cond=None):
        if self.variant == "cGAN" and cond is not None:
            if cond.ndim == 1:
                cond = F.one_hot(cond.long(), num_classes=2).float()
            z = torch.cat([z, cond], dim=-1)
        return self.generator(z)


class TransformerFamilyNet(nn.Module):
    def __init__(self, variant="Transformer", d_model=64, nhead=4, num_layers=2, num_classes=2, dropout=0.1):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.proj = nn.Linear(16, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        if x.ndim == 2:
            seq_len = max(1, x.shape[1] // 16)
            trimmed = x[:, : seq_len * 16]
            if trimmed.shape[1] < 16:
                trimmed = F.pad(trimmed, (0, 16 - trimmed.shape[1]))
                seq_len = 1
            tokens = trimmed.view(x.shape[0], seq_len, 16)
        else:
            tokens = x
            if tokens.shape[-1] != 16:
                tokens = F.pad(tokens, (0, max(0, 16 - tokens.shape[-1])))[..., :16]
        h = self.encoder(self.proj(tokens))
        return self.head(h.mean(dim=1))


class DeepProbabilisticNet(nn.Module):
    def __init__(self, variant="DBN", in_dim=32, hidden_dims=(64, 32), num_classes=2):
        super().__init__()
        self.variant = variant
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.Sigmoid()])
            prev = h
        self.rbm_stack = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, num_classes)

    def forward(self, x):
        h = self.rbm_stack(x.flatten(1))
        return self.classifier(h)


class GraphNeuralNet(nn.Module):
    def __init__(self, variant="GNN", in_features=16, hidden_dim=32, num_classes=2):
        super().__init__()
        self.variant = variant
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj=None):
        if x.ndim == 3:
            # Batch of node feature matrices [B, N, F]
            if adj is None:
                adj = torch.eye(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1, -1)
            h = F.relu(self.lin1(torch.bmm(adj, x)))
            out = self.lin2(torch.bmm(adj, h))
            return out.mean(dim=1)
        if adj is None:
            adj = torch.eye(x.shape[0], device=x.device)
        h = F.relu(self.lin1(torch.matmul(adj, x)))
        return self.lin2(torch.matmul(adj, h))


class DeepRLPolicyNet(nn.Module):
    def __init__(self, algo="DQN", state_dim=8, action_dim=4, hidden_dim=64):
        super().__init__()
        self.algo = algo
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim + (action_dim if algo == "DDPG" else 0), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action=None):
        q_or_policy = self.actor(state)
        if self.algo == "DQN":
            return q_or_policy
        critic_in = torch.cat([state, action], dim=-1) if (self.algo == "DDPG" and action is not None) else state
        value = self.critic(critic_in)
        return q_or_policy, value


class ComputerVisionTaskNet(nn.Module):
    def __init__(self, variant="U-Net", in_channels=3, num_classes=2):
        super().__init__()
        self.variant = variant
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, num_classes, 1))
        self.det_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, num_classes * 5))

    def forward(self, x):
        e1 = self.enc1(x)
        b = self.bottleneck(self.pool(e1))
        if self.variant in ("YOLO", "Mask R-CNN"):
            return self.det_head(b)
        u1 = torch.cat([self.up(b), e1], dim=1)
        return self.dec1(u1)

def get_deep_learning_category(model_name):
    for category, models in MODEL_CATALOGUE.items():
        if model_name in models:
            return category
    return None

def select_deep_learning_model(
    model_name,
    task="classification",
    hidden_layer_sizes=(128, 64),
    learning_rate_init=0.001,
    max_iter=200,
    batch_size=32,
    dropout=0.2,
    num_classes=2,
    latent_dim=32,
    sequence_length=20,
    input_dim=32,
    in_channels=3,
    random_state=42
):
    torch.manual_seed(random_state)

    category = get_deep_learning_category(model_name)
    if category is None:
        raise ValueError(f"Unknown deep learning model: {model_name}")

    out_dim = 1 if task == "regression" else num_classes

    if model_name == "Artificial Neural Network (ANN)":
        if task == "regression":
            model = MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                batch_size=batch_size,
                random_state=random_state,
            )
        else:
            model = MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                batch_size=batch_size,
                random_state=random_state,
            )
    elif category == "Convolutional Neural Networks":
        model = VisionCNNBackbone(
            variant=model_name,
            in_channels=in_channels,
            num_classes=out_dim,
            dropout=dropout,
        )
    elif category == "Recurrent Neural Networks":
        cell = "GRU" if "GRU" in model_name else ("LSTM" if "LSTM" in model_name else "RNN")
        hidden_size = hidden_layer_sizes[0] if isinstance(hidden_layer_sizes, (tuple, list)) else int(hidden_layer_sizes)
        model = SequenceRecurrentNet(
            cell_type=cell,
            input_size=max(1, input_dim // max(1, sequence_length)),
            hidden_size=hidden_size,
            out_features=out_dim,
            dropout=dropout,
        )
    elif category == "Autoencoder Models":
        variant = "VAE" if "VAE" in model_name else ("DAE" if "DAE" in model_name else ("SAE" if "SAE" in model_name else "AE"))
        model = AutoencoderFamilyNet(
            variant=variant,
            input_dim=input_dim,
            latent_dim=latent_dim,
        )
    elif category == "Generative Models":
        variant = (
            "cGAN" if "cGAN" in model_name else
            "DCGAN" if "DCGAN" in model_name else
            "WGAN" if "WGAN" in model_name else
            "CycleGAN" if "CycleGAN" in model_name else
            "StyleGAN" if "StyleGAN" in model_name else "GAN"
        )
        model = GenerativeAdversarialNet(
            variant=variant,
            latent_dim=latent_dim,
            out_dim=input_dim,
            num_classes=num_classes,
        )
    elif category == "Transformer-Based Models":
        d_model = hidden_layer_sizes[0] if isinstance(hidden_layer_sizes, (tuple, list)) else int(hidden_layer_sizes)
        d_model = max(4, (d_model // 4) * 4)  # nhead=4 ile tam bölünebilir olması için
        model = TransformerFamilyNet(
            variant=model_name,
            d_model=d_model,
            nhead=4,
            num_layers=2,
            num_classes=out_dim,
            dropout=dropout,
        )
    elif category == "Deep Probabilistic Models":
        variant = "DBM" if "DBM" in model_name else "DBN"
        model = DeepProbabilisticNet(
            variant=variant,
            in_dim=input_dim,
            hidden_dims=hidden_layer_sizes,
            num_classes=out_dim,
        )
    elif category == "Graph Neural Networks":
        hidden_dim = hidden_layer_sizes[0] if isinstance(hidden_layer_sizes, (tuple, list)) else int(hidden_layer_sizes)
        model = GraphNeuralNet(
            variant=model_name,
            in_features=input_dim,
            hidden_dim=hidden_dim,
            num_classes=out_dim,
        )
    elif category == "Deep Reinforcement Learning":
        algo = "PPO" if "PPO" in model_name else ("DDPG" if "DDPG" in model_name else "DQN")
        hidden_dim = hidden_layer_sizes[0] if isinstance(hidden_layer_sizes, (tuple, list)) else int(hidden_layer_sizes)
        model = DeepRLPolicyNet(
            algo=algo,
            state_dim=input_dim,
            action_dim=num_classes,
            hidden_dim=hidden_dim,
        )
    elif category == "Computer Vision Models":
        model = ComputerVisionTaskNet(
            variant=model_name,
            in_channels=in_channels,
            num_classes=out_dim,
        )
    else:
        model = TabularMLP(
            in_features=input_dim,
            hidden_dims=hidden_layer_sizes,
            out_features=out_dim,
            dropout=dropout,
        )

    return model, f"{model_name} [{category}]: {descriptions.get(model_name, 'Description not found.')}"