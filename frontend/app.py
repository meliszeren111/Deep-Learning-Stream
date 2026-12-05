import gc
import inspect
import io
import pickle
import sys
import tempfile
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.model_catalogue import MODEL_CATALOGUE
from process.data_loading.load_csv import load_csv_file
from process.data_loading.load_tsv import load_tsv_file
from process.data_loading.load_xlsx import load_xlsx_file
from process.data_splitting.split_data2 import split_data as run_split_data
from process.data_preprocessing.preprocess_data import preprocess_data as run_preprocess_data
from process.get_data.get_data2 import get_data_from_file_binary
from process.evaluation.evaluate import evaluate_model
from process.model_selection.select_model import select_deep_learning_model as run_select_model
from process.prediction.predict_data import predict_data as run_predict_data
from process.training.train_model import train_model as run_train_model

st.set_page_config(
    page_title="Deep Learning Stream",
    layout="wide",
    initial_sidebar_state="expanded",
)

import os
import psutil
import streamlit as st

st.set_page_config(page_title="Training Note", layout="centered")

st.markdown(
    """
    <style>
    .st-key-note_box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 16px;
        padding: 16px 20px;
    }
    /* İçerideki tüm elemanların kendi arka planını kapat */
    .st-key-note_box * {
        background-color: transparent !important;
        box-shadow: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(key="note_box"):   # border=True yok
    st.title("Model Training Note")
    st.write("**Quotas:** 512 MB RAM · ~0.1 CPU (no GPU) · 15-min spin-down · 750 hrs/mo")

    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    st.metric("Current Process RAM (RSS)", f"{rss_mb:.1f} MB / 512 MB")

    st.markdown(
        """
        ### Notes
        - Memory: Please avoid large data copies; keep datasets compact and use lightweight CPU estimators.
        - Compute & Time: No GPU and shared ~0.1 CPU; please run short experiments rather than heavy training jobs.
        """
    )




st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 2.8em;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_STATE = {
    "temp_id": None,
    "preprocessed_temp_id": None,
    "split_id": None,
    "model_id": None,
    "predictions_id": None,
    "columns": [],
    "upload_info": None,
    "preprocess_info": None,
    "split_info": None,
    "select_info": None,
    "train_info": None,
    "predict_info": None,
    "evaluate_info": None,
    "one_click_info": None,
    "artifacts": {},
}

for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = {} if k == "artifacts" else v


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _ensure_df(data: Any) -> Optional[pd.DataFrame]:
    if data is None:
        return None
    if hasattr(data, "toarray"):
        return pd.DataFrame(data.toarray())
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        if "df" in data and data["df"] is not None:
            return _ensure_df(data["df"])
        return pd.DataFrame([data])
    return pd.DataFrame(data)


def read_uploaded_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    filename_lower = filename.lower()
    try:
        df = get_data_from_file_binary(raw_bytes, filename_lower)
        df = _ensure_df(df)
        if df is not None:
            return df
    except Exception:
        pass

    bio = io.BytesIO(raw_bytes)
    if filename_lower.endswith(".csv"):
        return _ensure_df(load_csv_file(bio))
    if filename_lower.endswith(".tsv"):
        return _ensure_df(load_tsv_file(bio))
    if filename_lower.endswith((".xlsx", ".xls")):
        return _ensure_df(load_xlsx_file(bio))
    if filename_lower.endswith(".txt"):
        return pd.read_csv(bio, sep=None, engine="python")
    raise ValueError(f"Unsupported file format: {filename}")


class DataTypeEnum(str, Enum):
    ordinal = "ordinal"
    nonordinal = "nonordinal"
    image = "image"


class ModelTypeEnum(str, Enum):
    regression = "regression"
    classification = "classification"
    clustering = "clustering"
    dimensionality_reduction = "dimensionality_reduction"


class TabularMLP(nn.Module):
    """Flexible multi-layer perceptron for tabular / feature vector inputs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        dims = hidden_dims or [128, 64]
        layers: list[nn.Module] = []
        prev_dim = in_features
        for h in dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SequenceCNN1D(nn.Module):
    """1D convolutional network for sequential or feature-series data."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        channels: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(max(1, min(in_features, 16))),
            nn.Flatten(),
        )
        flat_dim = channels * max(1, min(in_features, 16))
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x.unsqueeze(1))
        return self.head(feat)


class LatentAutoEncoder(nn.Module):
    """AutoEncoder for dimensionality reduction / latent embeddings."""

    def __init__(self, in_features: int, latent_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_features),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


def sanitize_dl_params(model_type_val: str, model_name_val: str, params: dict) -> dict:
    """Validates deep learning training hyperparameters and applies safe defaults."""
    cleaned = dict(params)

    epochs = int(cleaned.get("epochs", 25))
    cleaned["epochs"] = max(1, min(epochs, 2000))

    batch_size = int(cleaned.get("batch_size", 32))
    cleaned["batch_size"] = max(1, min(batch_size, 4096))

    lr = float(cleaned.get("learning_rate", 1e-3))
    cleaned["learning_rate"] = lr if lr > 0 else 1e-3

    dropout = float(cleaned.get("dropout", 0.2))
    cleaned["dropout"] = max(0.0, min(dropout, 0.8))

    optimizer_name = str(cleaned.get("optimizer", "AdamW"))
    if optimizer_name not in {"Adam", "AdamW", "SGD", "RMSprop"}:
        optimizer_name = "AdamW"
    cleaned["optimizer"] = optimizer_name

    hidden_dims = cleaned.get("hidden_dims", [128, 64])
    if isinstance(hidden_dims, str):
        parsed_dims = [
            int(part.strip())
            for part in hidden_dims.split(",")
            if part.strip().isdigit() and int(part.strip()) > 0
        ]
        cleaned["hidden_dims"] = parsed_dims if parsed_dims else [128, 64]
    elif not isinstance(hidden_dims, (list, tuple)) or len(hidden_dims) == 0:
        cleaned["hidden_dims"] = [128, 64]

    if model_type_val == "dimensionality_reduction":
        cleaned["n_components"] = max(1, int(cleaned.get("n_components", 2)))

    cleaned["model_name"] = model_name_val
    cleaned["model_type"] = model_type_val
    return cleaned


def _invoke_external_dl_selector(model_type_val: str, model_name_val: str, params: dict) -> Optional[Any]:
    """Attempts to call external select_deep_learning_model with compatible arguments."""
    try:
        sig = inspect.signature(run_select_model)
        kwargs: Dict[str, Any] = {}
        for name in sig.parameters:
            if name in {"model_type", "task_type", "problem_type"}:
                kwargs[name] = model_type_val
            elif name in {"model_name", "architecture", "arch_name"}:
                kwargs[name] = model_name_val
            elif name in {"params", "config", "hyperparams"}:
                kwargs[name] = params
        if kwargs:
            return run_select_model(**kwargs)
        return run_select_model(model_type_val, model_name_val)
    except Exception:
        return None


class LocalDLPipelineEngine:
    """Local PyTorch Deep Learning execution layer replacing FastAPI endpoints."""

    def __init__(self, artifacts: dict):
        self.artifacts = artifacts
        self.temp_dir = os.path.join(tempfile.gettempdir(), "dl_pipeline_tmp_local")
        os.makedirs(self.temp_dir, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_store: Dict[str, Any] = {}
        self.latest_state: Dict[str, Optional[str]] = {
            "raw_temp_id": None,
            "preprocessed_temp_id": None,
            "active_temp_id": None,
            "split_id": None,
            "model_id": None,
            "predictions_id": None,
        }

    def _save_temp(self, payload: Any, existing_id: Optional[str] = None) -> str:
        temp_id = existing_id or new_id("tmp")
        self.artifacts[temp_id] = payload
        file_path = os.path.join(self.temp_dir, f"{temp_id}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return temp_id

    def _load_temp(self, temp_id: Optional[str]) -> Any:
        if not temp_id:
            return None
        if temp_id in self.artifacts:
            return self.artifacts[temp_id]
        file_path = os.path.join(self.temp_dir, f"{temp_id}.pkl")
        if os.path.exists(file_path):
            with open(file_path, "rb") as f:
                obj = pickle.load(f)
                self.artifacts[temp_id] = obj
                return obj
        raise FileNotFoundError(f"Temporary data '{temp_id}' not found.")

    def _resolve_available_temp_id(self, preferred_order: list[str]) -> Optional[str]:
        for key in preferred_order:
            candidate_id = self.latest_state.get(key)
            if candidate_id and (
                candidate_id in self.artifacts
                or os.path.exists(os.path.join(self.temp_dir, f"{candidate_id}.pkl"))
            ):
                return candidate_id
        return None

    def _to_float_array(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        elif hasattr(X, "toarray"):
            arr = np.asarray(X.toarray(), dtype=np.float32)
        else:
            arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _prepare_targets(self, y: Any, model_type_val: str) -> Tuple[Optional[np.ndarray], int, Optional[Dict[Any, int]]]:
        if y is None or model_type_val in {"clustering", "dimensionality_reduction"}:
            return None, 1, None

        raw_y = y.to_numpy() if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
        raw_y = np.squeeze(raw_y)

        if model_type_val == "classification":
            unique_vals = list(dict.fromkeys(raw_y.tolist()))
            label_map = {val: idx for idx, val in enumerate(unique_vals)}
            y_idx = np.asarray([label_map[v] for v in raw_y.tolist()], dtype=np.int64)
            num_classes = max(2, len(unique_vals))
            return y_idx, num_classes, label_map

        y_reg = np.asarray(raw_y, dtype=np.float32).reshape(-1, 1)
        return y_reg, 1, None

    def _build_optimizer(self, model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
        opt_name = cfg["optimizer"]
        lr = cfg["learning_rate"]
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        if opt_name == "Adam":
            return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        if opt_name == "SGD":
            return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        if opt_name == "RMSprop":
            return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _instantiate_net(self, cfg: dict, in_features: int, out_features: int) -> nn.Module:
        model_name = cfg["model_name"]
        model_type = cfg["model_type"]
        if model_type == "dimensionality_reduction" or "AutoEncoder" in model_name:
            latent_dim = int(cfg.get("n_components", 2))
            return LatentAutoEncoder(in_features=in_features, latent_dim=latent_dim)
        if "CNN" in model_name or "Conv" in model_name:
            return SequenceCNN1D(
                in_features=in_features,
                out_features=out_features,
                dropout=cfg["dropout"],
            )
        return TabularMLP(
            in_features=in_features,
            out_features=out_features,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        )

    def upload_data(self, filename: str, raw_bytes: bytes) -> dict:
        df = read_uploaded_dataframe(filename, raw_bytes)
        df = _ensure_df(df)
        temp_id = self._save_temp(df)

        self.latest_state["raw_temp_id"] = temp_id
        self.latest_state["preprocessed_temp_id"] = None
        self.latest_state["active_temp_id"] = temp_id
        self.latest_state["split_id"] = None
        self.latest_state["predictions_id"] = None

        return {
            "temp_id": temp_id,
            "filename": filename,
            "rows": int(df.shape[0]),
            "columns": list(df.columns),
            "preview": df.head(3).to_dict(orient="records"),
        }

    def preprocess_data(self, params: dict) -> dict:
        resolved_temp_id = (
            params.get("temp_id")
            or st.session_state.temp_id
            or self._resolve_available_temp_id(["raw_temp_id", "active_temp_id"])
        )
        source_data = self._load_temp(resolved_temp_id) if resolved_temp_id else params.get("df")
        payload_df = (
            source_data.get("df")
            if isinstance(source_data, dict) and "df" in source_data and len(source_data) == 1
            else source_data
        )
        parsed_df = _ensure_df(payload_df)
        if parsed_df is None:
            raise ValueError("No available dataset found for preprocessing.")

        data_type = params.get("data_type", "ordinal")
        dt_val = data_type.value if hasattr(data_type, "value") else data_type

        result = run_preprocess_data(
            parsed_df,
            scale=bool(params.get("scale", True)),
            normalize=bool(params.get("normalize", False)),
            encode=bool(params.get("encode", True)),
            data_type=dt_val,
        )
        processed_df = _ensure_df(result)
        saved_id = self._save_temp(processed_df)

        self.latest_state["preprocessed_temp_id"] = saved_id
        self.latest_state["active_temp_id"] = saved_id
        self.latest_state["split_id"] = None
        self.latest_state["predictions_id"] = None

        return {
            "temp_id": saved_id,
            "source_temp_id": resolved_temp_id,
            "rows": int(processed_df.shape[0]),
            "columns": list(processed_df.columns),
            "preview": processed_df.head(3).to_dict(orient="records"),
        }

    def split_data(self, params: dict) -> dict:
        resolved_temp_id = (
            params.get("temp_id")
            or st.session_state.preprocessed_temp_id
            or st.session_state.temp_id
            or self._resolve_available_temp_id([
                "preprocessed_temp_id",
                "active_temp_id",
                "raw_temp_id",
            ])
        )
        source_data = self._load_temp(resolved_temp_id) if resolved_temp_id else params.get("df")
        payload_df = (
            source_data.get("df")
            if isinstance(source_data, dict) and "df" in source_data and len(source_data) == 1
            else source_data
        )
        parsed_df = _ensure_df(payload_df)

        data_type = params.get("data_type", "ordinal")
        dt_val = data_type.value if hasattr(data_type, "value") else data_type

        X_train, X_test, y_train, y_test = run_split_data(
            df=parsed_df,
            huggingface_dataset=params.get("huggingface_dataset"),
            data_type=dt_val,
            ylabel=params.get("ylabel"),
            test_size=float(params.get("test_size", 0.2)),
            train_size=float(params.get("train_size", 0.8)),
            split_by=params.get("split_by", "train"),
            left_size=float(params.get("left_size", 0.8)),
            right_size=float(params.get("right_size", 0.2)),
            shuffle=bool(params.get("shuffle", True)),
            random_state=int(params.get("random_state", 42)),
        )

        split_id = self._save_temp({
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        })
        self.latest_state["split_id"] = split_id
        self.latest_state["predictions_id"] = None

        return {
            "split_id": split_id,
            "source_temp_id": resolved_temp_id,
            "X_train_shape": getattr(X_train, "shape", None),
            "X_test_shape": getattr(X_test, "shape", None),
        }

    def select_model(self, params: dict) -> dict:
        model_type = params.get("model_type", "regression")
        model_name = params.get("model_name", "TabularMLP")
        model_type_val = model_type.value if hasattr(model_type, "value") else model_type
        model_name_val = model_name.value if hasattr(model_name, "value") else model_name

        external_spec = _invoke_external_dl_selector(model_type_val, model_name_val, params)
        merged_params = dict(params)
        if isinstance(external_spec, dict):
            for key, val in external_spec.items():
                if key not in merged_params or merged_params[key] is None:
                    merged_params[key] = val

        dl_cfg = sanitize_dl_params(model_type_val, model_name_val, merged_params)
        model_id = new_id("dl_model")

        bundle = {
            "backend": "pytorch",
            "config": dl_cfg,
            "external_selector_output": external_spec,
            "net": None,
            "in_features": None,
            "out_features": None,
            "label_map": None,
            "history": [],
        }
        self.model_store[model_id] = bundle
        self.artifacts[model_id] = bundle
        self.latest_state["model_id"] = model_id

        return {
            "model_id": model_id,
            "model_name": model_name_val,
            "model_type": model_type_val,
            "device": str(self.device),
            "model_info": dl_cfg,
        }

    def _fit_pytorch_bundle(self, bundle: dict, X_train_raw: Any, y_train_raw: Any) -> dict:
        cfg = bundle["config"]
        model_type_val = cfg["model_type"]

        torch.manual_seed(int(cfg.get("random_state", 42)))
        X_arr = self._to_float_array(X_train_raw)
        in_features = int(X_arr.shape[1])

        y_prep, out_features, label_map = self._prepare_targets(y_train_raw, model_type_val)
        net = self._instantiate_net(cfg, in_features=in_features, out_features=out_features).to(self.device)
        optimizer = self._build_optimizer(net, cfg)

        if model_type_val == "classification":
            criterion = nn.CrossEntropyLoss()
            y_tensor = torch.from_numpy(y_prep).long()
            dataset = TensorDataset(torch.from_numpy(X_arr), y_tensor)
        elif model_type_val == "dimensionality_reduction":
            criterion = nn.MSELoss()
            dataset = TensorDataset(torch.from_numpy(X_arr))
        else:
            criterion = nn.MSELoss()
            y_tensor = torch.from_numpy(y_prep).float()
            dataset = TensorDataset(torch.from_numpy(X_arr), y_tensor)

        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)
        history: list[dict[str, float]] = []

        net.train()
        for epoch in range(cfg["epochs"]):
            epoch_loss = 0.0
            n_batches = 0
            for batch in loader:
                optimizer.zero_grad()
                if model_type_val == "dimensionality_reduction":
                    bx = batch[0].to(self.device)
                    _, recon = net(bx)
                    loss = criterion(recon, bx)
                else:
                    bx, by = batch[0].to(self.device), batch[1].to(self.device)
                    out = net(bx)
                    if model_type_val == "classification":
                        loss = criterion(out, by)
                    else:
                        loss = criterion(out.view(-1, 1), by.view(-1, 1))
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1

            history.append({
                "epoch": float(epoch + 1),
                "loss": epoch_loss / max(1, n_batches),
            })

        net.eval()
        bundle["net"] = net
        bundle["in_features"] = in_features
        bundle["out_features"] = out_features
        bundle["label_map"] = label_map
        bundle["history"] = history
        return bundle

    def _predict_pytorch_bundle(self, bundle: dict, X_raw: Any) -> np.ndarray:
        net: Optional[nn.Module] = bundle.get("net")
        if net is None:
            raise ValueError("PyTorch model is not trained yet.")

        cfg = bundle["config"]
        model_type_val = cfg["model_type"]
        X_arr = self._to_float_array(X_raw)

        net.eval()
        preds_list: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_arr), cfg["batch_size"]):
                bx = torch.from_numpy(X_arr[i : i + cfg["batch_size"]]).to(self.device)
                if isinstance(net, LatentAutoEncoder):
                    z, _ = net(bx)
                    out_np = z.cpu().numpy()
                else:
                    out = net(bx)
                    if model_type_val == "classification":
                        out_np = torch.argmax(out, dim=-1).cpu().numpy()
                    else:
                        out_np = out.squeeze(-1).cpu().numpy()
                preds_list.append(out_np)

        return np.concatenate(preds_list, axis=0) if preds_list else np.array([])

    def train_model(self, params: dict) -> dict:
        resolved_split_id = (
            params.get("split_id")
            or st.session_state.split_id
            or self.latest_state.get("split_id")
        )
        if not resolved_split_id:
            raise ValueError("No split dataset found. Pass split_id or run Split Dataset first.")

        split_bundle = self._load_temp(resolved_split_id)
        if not isinstance(split_bundle, dict):
            raise ValueError(f"Invalid split data in '{resolved_split_id}'.")

        X_train = split_bundle.get("X_train")
        y_train = split_bundle.get("y_train")

        resolved_model_id = (
            params.get("model_id")
            or st.session_state.model_id
            or self.latest_state.get("model_id")
        )
        target_model = self.model_store.get(resolved_model_id) or self.artifacts.get(resolved_model_id)
        if not resolved_model_id or target_model is None:
            raise ValueError("No model found. Call Create / Select Model first or pass a valid model_id.")

        if isinstance(target_model, dict) and target_model.get("backend") == "pytorch":
            trained = self._fit_pytorch_bundle(target_model, X_train, y_train)
            final_loss = trained["history"][-1]["loss"] if trained["history"] else None
        else:
            trained = run_train_model(target_model, X_train, y_train)
            final_loss = None

        self.model_store[resolved_model_id] = trained
        self.artifacts[resolved_model_id] = trained
        self.latest_state["model_id"] = resolved_model_id
        self.latest_state["split_id"] = resolved_split_id

        return {
            "model_id": resolved_model_id,
            "split_id": resolved_split_id,
            "status": "trained",
            "final_loss": final_loss,
            "history": trained.get("history", []) if isinstance(trained, dict) else [],
        }

    def predict_data(self, params: dict) -> dict:
        resolved_split_id = (
            params.get("split_id")
            or st.session_state.split_id
            or self.latest_state.get("split_id")
        )
        if not resolved_split_id:
            raise ValueError("No split dataset found. Pass split_id or run Split Dataset first.")

        split_bundle = self._load_temp(resolved_split_id)
        if not isinstance(split_bundle, dict):
            raise ValueError(f"Invalid split data in '{resolved_split_id}'.")

        X_test = split_bundle.get("X_test")
        if X_test is None:
            raise ValueError(f"X_test not found in split '{resolved_split_id}'.")

        resolved_model_id = (
            params.get("model_id")
            or st.session_state.model_id
            or self.latest_state.get("model_id")
        )
        target_model = self.model_store.get(resolved_model_id) or self.artifacts.get(resolved_model_id)
        if not resolved_model_id or target_model is None:
            raise ValueError("No trained model found for prediction. Run Train Model first or pass a valid model_id.")

        if isinstance(target_model, dict) and target_model.get("backend") == "pytorch":
            predictions = self._predict_pytorch_bundle(target_model, X_test)
        else:
            try:
                predictions = run_predict_data(target_model, X_test)
            except Exception:
                if hasattr(target_model, "transform"):
                    predictions = target_model.transform(X_test)
                else:
                    raise

        pred_list = predictions.tolist() if hasattr(predictions, "tolist") else predictions
        predictions_id = self._save_temp(pred_list)

        self.latest_state["predictions_id"] = predictions_id
        self.latest_state["model_id"] = resolved_model_id
        self.latest_state["split_id"] = resolved_split_id

        return {
            "predictions_id": predictions_id,
            "model_id": resolved_model_id,
            "split_id": resolved_split_id,
            "predictions": pred_list,
        }

    def evaluate_model(self, params: dict) -> dict:
        resolved_split_id = (
            params.get("split_id")
            or params.get("split_temp_id")
            or st.session_state.split_id
            or self.latest_state.get("split_id")
        )
        split_bundle = self._load_temp(resolved_split_id) if resolved_split_id else {}
        if not isinstance(split_bundle, dict):
            split_bundle = {}

        X = split_bundle.get("X_test")
        y_test = split_bundle.get("y_test")
        y = split_bundle.get("y_test")
        labels_pred = None
        X_original = None
        X_embedded = None

        resolved_predictions_id = (
            params.get("predictions_id")
            or st.session_state.predictions_id
            or self.latest_state.get("predictions_id")
        )
        y_pred = self._load_temp(resolved_predictions_id) if resolved_predictions_id else None

        eval_type = params.get("type", "regression")
        eval_type_val = eval_type.value if hasattr(eval_type, "value") else eval_type

        if y_pred is not None and eval_type_val == "clustering":
            labels_pred = np.asarray(y_pred)

        if eval_type_val == "dimensionality_reduction":
            raw_orig = X if X is not None else split_bundle.get("X_train")
            X_original = np.asarray(raw_orig) if raw_orig is not None else None
            X_embedded = np.asarray(y_pred) if y_pred is not None else None

        raw_eval = evaluate_model(
            eval_type_val,
            X,
            labels_pred,
            y_test,
            y_pred,
            X_original,
            X_embedded,
            y,
            int(params.get("n_neighbors", 10)),
        )

        if raw_eval is None or (isinstance(raw_eval, dict) and len(raw_eval) == 0):
            return {
                "status": "evaluated_empty",
                "split_id": resolved_split_id,
                "predictions_id": resolved_predictions_id,
                "type": eval_type_val,
                "X_original_shape": getattr(X_original, "shape", None),
                "X_embedded_shape": getattr(X_embedded, "shape", None),
                "note": "evaluate_model returned None/empty; check process/evaluation/evaluate.py.",
            }

        if isinstance(raw_eval, dict):
            return {
                "split_id": resolved_split_id,
                "predictions_id": resolved_predictions_id,
                "type": eval_type_val,
                **raw_eval,
            }

        return {
            "split_id": resolved_split_id,
            "predictions_id": resolved_predictions_id,
            "type": eval_type_val,
            "metrics": raw_eval,
        }

    def one_click(self, filename: str, raw_bytes: bytes, params: dict) -> dict:
        upload_res = self.upload_data(filename, raw_bytes)
        st.session_state.temp_id = upload_res["temp_id"]
        st.session_state.columns = upload_res["columns"]

        prep_res = self.preprocess_data({**params, "temp_id": upload_res["temp_id"]})
        st.session_state.preprocessed_temp_id = prep_res["temp_id"]

        split_res = self.split_data({**params, "temp_id": prep_res["temp_id"]})
        st.session_state.split_id = split_res["split_id"]

        sel_res = self.select_model(params)
        st.session_state.model_id = sel_res["model_id"]

        train_res = self.train_model({
            "split_id": split_res["split_id"],
            "model_id": sel_res["model_id"],
        })

        pred_res = self.predict_data({
            "split_id": split_res["split_id"],
            "model_id": sel_res["model_id"],
        })
        st.session_state.predictions_id = pred_res["predictions_id"]

        eval_res = self.evaluate_model({
            "split_id": split_res["split_id"],
            "predictions_id": pred_res["predictions_id"],
            "type": params.get("model_type", "regression"),
            "n_neighbors": params.get("n_neighbors", 10),
        })

        return {
            "status": "Success",
            "upload": upload_res,
            "preprocess": prep_res,
            "split": split_res,
            "select": sel_res,
            "train": train_res,
            "predict": pred_res,
            "evaluate": eval_res,
        }


if "dl_engine" not in st.session_state:
    st.session_state.dl_engine = LocalDLPipelineEngine(st.session_state.artifacts)

engine: LocalDLPipelineEngine = st.session_state.dl_engine

# --- Sidebar: Temporary IDs & Active State ---
with st.sidebar:
    st.header("Temporary IDs & State")
    st.caption(f"Compute device: `{engine.device}`")

    st.session_state.temp_id = st.text_input(
        "Raw / Active temp_id",
        value=st.session_state.temp_id or "",
        placeholder="e.g. tmp_a1b2c3d4",
    ).strip() or None

    st.session_state.preprocessed_temp_id = st.text_input(
        "Preprocessed temp_id",
        value=st.session_state.preprocessed_temp_id or "",
        placeholder="e.g. tmp_e5f6g7h8",
    ).strip() or None

    st.session_state.split_id = st.text_input(
        "Split ID (split_id)",
        value=st.session_state.split_id or "",
        placeholder="e.g. tmp_1234abcd",
    ).strip() or None

    st.session_state.model_id = st.text_input(
        "Model ID (model_id)",
        value=st.session_state.model_id or "",
        placeholder="e.g. dl_model_9876efgh",
    ).strip() or None

    st.session_state.predictions_id = st.text_input(
        "Predictions ID (predictions_id)",
        value=st.session_state.predictions_id or "",
        placeholder="e.g. tmp_fedcba98",
    ).strip() or None

    if st.button("Reset Session & Artifacts"):
        for k, v in DEFAULT_STATE.items():
            if k != "artifacts":
                st.session_state[k] = v
        st.session_state.artifacts.clear()
        st.session_state.dl_engine = LocalDLPipelineEngine(st.session_state.artifacts)
        gc.collect()
        st.rerun()

st.title("Deep Learning Stream")

tab_upload, tab_prep, tab_split, tab_train, tab_pred, tab_eval, tab_oneclick = st.tabs([
    "1. Upload",
    "2. Preprocess",
    "3. Split",
    "4. Model & Train",
    "5. Predict",
    "6. Evaluate",
    "7. One-Click",
])

# --- 1. Upload ---
with tab_upload:
    st.subheader("Upload Dataset")
    uploaded_file = st.file_uploader(
        "Choose a data file",
        type=["csv", "tsv", "xlsx", "xls", "txt"],
    )
    if uploaded_file is not None and st.button("Upload & Register Dataset"):
        try:
            info = engine.upload_data(uploaded_file.name, uploaded_file.getvalue())
            st.session_state.upload_info = info
            st.session_state.temp_id = info["temp_id"]
            st.session_state.columns = info["columns"]
            st.success(f"Uploaded with temp_id: `{info['temp_id']}`")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if st.session_state.upload_info:
        st.json(st.session_state.upload_info)

# --- 2. Preprocess ---
with tab_prep:
    st.subheader("Preprocess Dataset")
    prep_temp_id = st.text_input(
        "Source temp_id for preprocessing",
        value=st.session_state.temp_id or "",
        key="prep_src_id_input",
    ).strip() or None

    col1, col2, col3, col4 = st.columns(4)
    scale = col1.checkbox("Scale", value=True)
    normalize = col2.checkbox("Normalize", value=False)
    encode = col3.checkbox("Encode", value=True)
    data_type = col4.selectbox("Data Type", [e.value for e in DataTypeEnum], index=0)

    if st.button("Run Preprocessing"):
        try:
            info = engine.preprocess_data({
                "temp_id": prep_temp_id,
                "scale": scale,
                "normalize": normalize,
                "encode": encode,
                "data_type": data_type,
            })
            st.session_state.preprocess_info = info
            st.session_state.preprocessed_temp_id = info["temp_id"]
            st.session_state.temp_id = info["temp_id"]
            st.session_state.columns = info["columns"]
            st.success(f"Preprocessed temp_id: `{info['temp_id']}`")
        except Exception as exc:
            st.error(f"Preprocessing failed: {exc}")

    if st.session_state.preprocess_info:
        st.json(st.session_state.preprocess_info)

# --- 3. Split ---
with tab_split:
    st.subheader("Split Dataset")
    split_src_id = st.text_input(
        "Source temp_id for splitting",
        value=st.session_state.preprocessed_temp_id or st.session_state.temp_id or "",
        key="split_src_id_input",
    ).strip() or None

    col1, col2, col3 = st.columns(3)
    ylabel = col1.text_input("Target column (ylabel)", value="")
    test_size = col2.number_input("Test size", min_value=0.05, max_value=0.9, value=0.2, step=0.05)
    random_state = col3.number_input("Random state", min_value=0, value=42, step=1)

    col4, col5, col6 = st.columns(3)
    train_size = col4.number_input("Train size", min_value=0.05, max_value=0.95, value=0.8, step=0.05)
    split_by = col5.text_input("Split by", value="train")
    shuffle = col6.checkbox("Shuffle", value=True)

    if st.button("Run Train/Test Split"):
        try:
            info = engine.split_data({
                "temp_id": split_src_id,
                "ylabel": ylabel.strip() or None,
                "test_size": test_size,
                "train_size": train_size,
                "split_by": split_by,
                "shuffle": shuffle,
                "random_state": random_state,
                "data_type": data_type if "data_type" in locals() else "ordinal",
            })
            st.session_state.split_info = info
            st.session_state.split_id = info["split_id"]
            st.success(f"Created split_id: `{info['split_id']}`")
        except Exception as exc:
            st.error(f"Split failed: {exc}")

    if st.session_state.split_info:
        st.json(st.session_state.split_info)

# --- 4. Model & Train ---
with tab_train:
    st.subheader("Select & Train Deep Learning Model")

    col1, col2 = st.columns(2)
    model_type = col1.selectbox("Model / Task Type", [e.value for e in ModelTypeEnum], index=0)
    catalogue_models = list(MODEL_CATALOGUE.keys()) if isinstance(MODEL_CATALOGUE, dict) else []
    default_archs = ["TabularMLP", "SequenceCNN1D", "LatentAutoEncoder"]
    arch_options = list(dict.fromkeys(default_archs + catalogue_models))
    model_name = col2.selectbox("Model Architecture", arch_options, index=0)

    c1, c2, c3, c4 = st.columns(4)
    epochs = c1.number_input("Epochs", min_value=1, max_value=2000, value=25, step=1)
    batch_size = c2.number_input("Batch Size", min_value=1, max_value=4096, value=32, step=1)
    learning_rate = c3.number_input("Learning Rate", min_value=1e-6, max_value=1.0, value=1e-3, format="%.6f")
    dropout = c4.number_input("Dropout", min_value=0.0, max_value=0.8, value=0.2, step=0.05)

    c5, c6, c7 = st.columns(3)
    optimizer_name = c5.selectbox("Optimizer", ["AdamW", "Adam", "SGD", "RMSprop"], index=0)
    hidden_dims_str = c6.text_input("Hidden Dims (comma-separated)", value="128, 64")
    n_components = c7.number_input("Latent Dim / n_components", min_value=1, max_value=256, value=2, step=1)

    if st.session_state.get("train_split_id_input") != (st.session_state.split_id or ""):
        st.session_state.train_split_id_input = st.session_state.split_id or ""

    train_split_id = st.text_input(
        "split_id for training",
        key="train_split_id_input",
    ).strip() or None

    train_model_id = st.text_input(
        "model_id (leave blank to create a new model)",
        value=st.session_state.model_id or "",
        key="train_model_id_input",
    ).strip() or None

    model_params = {
        "model_type": model_type,
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "optimizer": optimizer_name,
        "hidden_dims": hidden_dims_str,
        "n_components": n_components,
    }

    b1, b2 = st.columns(2)
    if b1.button("Create / Select Model"):
        try:
            sel_info = engine.select_model(model_params)
            st.session_state.select_info = sel_info
            st.session_state.model_id = sel_info["model_id"]
            st.success(f"Model created: `{sel_info['model_id']}`")
        except Exception as exc:
            st.error(f"Model selection failed: {exc}")

    if b2.button("Train Model"):
        try:
            active_mid = train_model_id or st.session_state.model_id
            if not active_mid:
                sel_info = engine.select_model(model_params)
                st.session_state.select_info = sel_info
                active_mid = sel_info["model_id"]
                st.session_state.model_id = active_mid

            tr_info = engine.train_model({
                "split_id": train_split_id,
                "model_id": active_mid,
            })
            st.session_state.train_info = tr_info
            st.session_state.model_id = tr_info["model_id"]
            st.success(f"Training completed for model_id: `{tr_info['model_id']}`")
        except Exception as exc:
            st.error(f"Training failed: {exc}")

    if st.session_state.select_info:
        st.markdown("**Selected Model Config**")
        st.json(st.session_state.select_info)

    if st.session_state.train_info:
        st.markdown("**Training Result**")
        st.json({k: v for k, v in st.session_state.train_info.items() if k != "history"})
        history = st.session_state.train_info.get("history")
        if history:
            hist_df = pd.DataFrame(history).set_index("epoch")
            st.line_chart(hist_df["loss"])

# --- 5. Predict ---
with tab_pred:
    st.subheader("Generate Predictions")
    p_col1, p_col2 = st.columns(2)
    pred_split_id = p_col1.text_input(
        "split_id for prediction",
        value=st.session_state.split_id or "",
        key="pred_split_id_input",
    ).strip() or None
    pred_model_id = p_col2.text_input(
        "model_id for prediction",
        value=st.session_state.model_id or "",
        key="pred_model_id_input",
    ).strip() or None

    if st.button("Run Prediction"):
        try:
            pred_info = engine.predict_data({
                "split_id": pred_split_id,
                "model_id": pred_model_id,
            })
            st.session_state.predict_info = pred_info
            st.session_state.predictions_id = pred_info["predictions_id"]
            st.success(f"Predictions saved under predictions_id: `{pred_info['predictions_id']}`")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    if st.session_state.predict_info:
        st.json({
            "predictions_id": st.session_state.predict_info.get("predictions_id"),
            "model_id": st.session_state.predict_info.get("model_id"),
            "split_id": st.session_state.predict_info.get("split_id"),
            "predictions_preview": st.session_state.predict_info.get("predictions", [])[:20],
        })

# --- 6. Evaluate ---
with tab_eval:
    st.subheader("Evaluate Model")
    e_col1, e_col2, e_col3 = st.columns(3)
    eval_split_id = e_col1.text_input(
        "split_id for evaluation",
        value=st.session_state.split_id or "",
        key="eval_split_id_input",
    ).strip() or None
    eval_predictions_id = e_col2.text_input(
        "predictions_id for evaluation",
        value=st.session_state.predictions_id or "",
        key="eval_predictions_id_input",
    ).strip() or None
    eval_type = e_col3.selectbox(
        "Evaluation Type",
        [e.value for e in ModelTypeEnum],
        index=0,
        key="eval_type_select",
    )
    n_neighbors = st.number_input("n_neighbors (for manifold / DR metrics)", min_value=1, max_value=100, value=10, step=1)

    if st.button("Run Evaluation"):
        try:
            eval_info = engine.evaluate_model({
                "split_id": eval_split_id,
                "predictions_id": eval_predictions_id,
                "type": eval_type,
                "n_neighbors": n_neighbors,
            })
            st.session_state.evaluate_info = eval_info
            st.success("Evaluation completed.")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

    if st.session_state.evaluate_info:
        st.json(st.session_state.evaluate_info)

# --- 7. One-Click ---
with tab_oneclick:
    st.subheader("One-Click End-to-End Pipeline")
    oc_file = st.file_uploader(
        "Dataset file for One-Click run",
        type=["csv", "tsv", "xlsx", "xls", "txt"],
        key="oc_file_uploader",
    )
    oc_col1, oc_col2, oc_col3 = st.columns(3)
    oc_ylabel = oc_col1.text_input("Target column (ylabel)", value="", key="oc_ylabel")
    oc_model_type = oc_col2.selectbox("Task Type", [e.value for e in ModelTypeEnum], index=0, key="oc_mtype")
    oc_model_name = oc_col3.selectbox("Architecture", arch_options, index=0, key="oc_mname")

    if st.button("Run One-Click Pipeline"):
        if oc_file is None:
            st.warning("Please upload a dataset file first.")
        else:
            try:
                oc_res = engine.one_click(
                    oc_file.name,
                    oc_file.getvalue(),
                    {
                        "ylabel": oc_ylabel.strip() or None,
                        "model_type": oc_model_type,
                        "model_name": oc_model_name,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                        "dropout": dropout,
                        "optimizer": optimizer_name,
                        "hidden_dims": hidden_dims_str,
                        "n_components": n_components,
                        "n_neighbors": n_neighbors,
                    },
                )
                st.session_state.one_click_info = oc_res
                st.session_state.upload_info = oc_res["upload"]
                st.session_state.preprocess_info = oc_res["preprocess"]
                st.session_state.split_info = oc_res["split"]
                st.session_state.select_info = oc_res["select"]
                st.session_state.train_info = oc_res["train"]
                st.session_state.predict_info = oc_res["predict"]
                st.session_state.evaluate_info = oc_res["evaluate"]
                st.success("One-click pipeline finished.")
            except Exception as exc:
                st.error(f"One-click pipeline failed: {exc}")

    if st.session_state.one_click_info:
        st.json(st.session_state.one_click_info)