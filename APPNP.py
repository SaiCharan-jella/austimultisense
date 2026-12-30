import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


class APPNPClassifier:
    """
    Improved Approximate Personalized Propagation of Neural Predictions
    (APPNP) classifier for binary/multiclass classification.

    Main components:
    1. Standardized feature representation
    2. Cosine-similarity k-NN graph
    3. Symmetric weighted graph propagation
    4. Neural prediction network
    5. APPNP propagation
    6. Class-weighted loss
    7. Early stopping
    8. Model save/load
    """

    def __init__(
        self,
        hidden_dim=256,
        output_dim=2,
        k=5,
        alpha=0.2,
        propagation_steps=10,
        learning_rate=0.003,
        epochs=500,
        weight_decay=1e-4,
        dropout=0.2,
        random_state=42,
        verbose=True,
        patience=80,
        min_delta=1e-5
    ):

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.k = k
        self.alpha = alpha
        self.propagation_steps = propagation_steps
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.random_state = random_state
        self.verbose = verbose

        self.patience = patience
        self.min_delta = min_delta

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = None
        self.scaler = StandardScaler()

        self.X_train = None
        self.y_train = None

        self.classes_ = None
        self.n_features_ = None

        self.class_weights_ = None
        self.training_loss_ = []

    # =========================================================
    # APPNP NEURAL NETWORK
    # =========================================================

    class APPNPNet(nn.Module):

        def __init__(
            self,
            input_dim,
            hidden_dim,
            output_dim,
            alpha,
            propagation_steps,
            dropout
        ):

            super().__init__()

            self.fc1 = nn.Linear(
                input_dim,
                hidden_dim
            )

            self.fc2 = nn.Linear(
                hidden_dim,
                hidden_dim
            )

            self.fc3 = nn.Linear(
                hidden_dim,
                output_dim
            )

            self.bn1 = nn.BatchNorm1d(
                hidden_dim
            )

            self.bn2 = nn.BatchNorm1d(
                hidden_dim
            )

            self.alpha = alpha
            self.propagation_steps = propagation_steps
            self.dropout = dropout

        def forward(
            self,
            x,
            edge_index,
            edge_weight=None
        ):

            # -------------------------------------------------
            # Neural prediction layers
            # -------------------------------------------------

            x = self.fc1(x)

            x = self.bn1(x)

            x = F.relu(x)

            x = F.dropout(
                x,
                p=self.dropout,
                training=self.training
            )

            x = self.fc2(x)

            x = self.bn2(x)

            x = F.relu(x)

            x = F.dropout(
                x,
                p=self.dropout,
                training=self.training
            )

            prediction = self.fc3(x)

            initial_prediction = prediction.clone()

            # -------------------------------------------------
            # Graph propagation
            # -------------------------------------------------

            row = edge_index[0]
            col = edge_index[1]

            for _ in range(
                self.propagation_steps
            ):

                propagated = torch.zeros_like(
                    prediction
                )

                if edge_weight is None:

                    propagated.index_add_(
                        0,
                        row,
                        prediction[col]
                    )

                    degree = torch.zeros(
                        prediction.size(0),
                        device=prediction.device
                    )

                    degree.index_add_(
                        0,
                        row,
                        torch.ones(
                            row.shape[0],
                            device=prediction.device
                        )
                    )

                    degree = degree.clamp(
                        min=1.0
                    ).unsqueeze(1)

                    propagated = (
                        propagated / degree
                    )

                else:

                    weighted_messages = (
                        prediction[col]
                        * edge_weight.unsqueeze(1)
                    )

                    propagated.index_add_(
                        0,
                        row,
                        weighted_messages
                    )

                    degree = torch.zeros(
                        prediction.size(0),
                        device=prediction.device
                    )

                    degree.index_add_(
                        0,
                        row,
                        edge_weight
                    )

                    degree = degree.clamp(
                        min=1e-8
                    ).unsqueeze(1)

                    propagated = (
                        propagated / degree
                    )

                # APPNP personalized propagation
                prediction = (
                    (1.0 - self.alpha)
                    * propagated
                    +
                    self.alpha
                    * initial_prediction
                )

            return prediction

    # =========================================================
    # BUILD WEIGHTED COSINE k-NN GRAPH
    # =========================================================

    def build_knn_graph(self, X):

        X = np.asarray(
            X,
            dtype=np.float32
        )

        n_samples = X.shape[0]

        if n_samples <= 1:

            raise ValueError(
                "At least two samples are required "
                "to construct the APPNP graph."
            )

        k_value = min(
            self.k + 1,
            n_samples
        )

        # -----------------------------------------------------
        # Normalize feature vectors
        # -----------------------------------------------------

        norms = np.linalg.norm(
            X,
            axis=1,
            keepdims=True
        )

        norms = np.maximum(
            norms,
            1e-12
        )

        X_normalized = (
            X / norms
        )

        # -----------------------------------------------------
        # Cosine distance
        # -----------------------------------------------------

        knn = NearestNeighbors(
            n_neighbors=k_value,
            metric="cosine"
        )

        knn.fit(
            X_normalized
        )

        distances, indices = (
            knn.kneighbors(
                X_normalized
            )
        )

        source_nodes = []
        target_nodes = []
        edge_weights = []

        # -----------------------------------------------------
        # Construct weighted undirected graph
        # -----------------------------------------------------

        for i in range(
            n_samples
        ):

            for j in range(
                1,
                indices.shape[1]
            ):

                neighbor = int(
                    indices[i, j]
                )

                distance = float(
                    distances[i, j]
                )

                # cosine similarity
                similarity = 1.0 - distance

                similarity = max(
                    similarity,
                    0.0
                )

                # Avoid zero-weight edges
                similarity = max(
                    similarity,
                    1e-6
                )

                # Forward edge
                source_nodes.append(
                    i
                )

                target_nodes.append(
                    neighbor
                )

                edge_weights.append(
                    similarity
                )

                # Reverse edge
                source_nodes.append(
                    neighbor
                )

                target_nodes.append(
                    i
                )

                edge_weights.append(
                    similarity
                )

        edge_index = torch.tensor(
            [
                source_nodes,
                target_nodes
            ],
            dtype=torch.long,
            device=self.device
        )

        edge_weight = torch.tensor(
            edge_weights,
            dtype=torch.float32,
            device=self.device
        )

        return (
            edge_index,
            edge_weight
        )

    # =========================================================
    # FIT APPNP
    # =========================================================

    def fit(
        self,
        X,
        y
    ):

        torch.manual_seed(
            self.random_state
        )

        np.random.seed(
            self.random_state
        )

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(
                self.random_state
            )

        X = np.asarray(
            X,
            dtype=np.float32
        )

        y = np.asarray(
            y,
            dtype=np.int64
        )

        if X.ndim != 2:

            raise ValueError(
                "X must be a 2-dimensional array."
            )

        if len(X) != len(y):

            raise ValueError(
                "X and y must contain "
                "the same number of samples."
            )

        # -----------------------------------------------------
        # Store training data
        # -----------------------------------------------------

        self.X_train = X.copy()

        self.y_train = y.copy()

        self.classes_ = np.unique(
            y
        )

        self.n_features_ = X.shape[1]

        # -----------------------------------------------------
        # Standardize features
        # -----------------------------------------------------

        X_scaled = (
            self.scaler.fit_transform(
                X
            )
        )

        # -----------------------------------------------------
        # Build graph
        # -----------------------------------------------------

        (
            edge_index,
            edge_weight
        ) = self.build_knn_graph(
            X_scaled
        )

        # -----------------------------------------------------
        # Convert to tensors
        # -----------------------------------------------------

        X_tensor = torch.tensor(
            X_scaled,
            dtype=torch.float32,
            device=self.device
        )

        y_tensor = torch.tensor(
            y,
            dtype=torch.long,
            device=self.device
        )

        # -----------------------------------------------------
        # Create model
        # -----------------------------------------------------

        self.model = self.APPNPNet(
            input_dim=self.n_features_,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            alpha=self.alpha,
            propagation_steps=self.propagation_steps,
            dropout=self.dropout
        ).to(
            self.device
        )

        # -----------------------------------------------------
        # Class weights
        # -----------------------------------------------------

        unique_classes = np.unique(
            y
        )

        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=unique_classes,
            y=y
        )

        weights = np.ones(
            self.output_dim,
            dtype=np.float32
        )

        for cls, weight in zip(
            unique_classes,
            class_weights
        ):

            if int(cls) < self.output_dim:

                weights[
                    int(cls)
                ] = weight

        self.class_weights_ = weights

        class_weights_tensor = torch.tensor(
            weights,
            dtype=torch.float32,
            device=self.device
        )

        # -----------------------------------------------------
        # Optimizer
        # -----------------------------------------------------

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # -----------------------------------------------------
        # Loss
        # -----------------------------------------------------

        criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor
        )

        # -----------------------------------------------------
        # Learning-rate scheduler
        # -----------------------------------------------------

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=25
        )

        # -----------------------------------------------------
        # Training
        # -----------------------------------------------------

        self.training_loss_ = []

        best_loss = float(
            "inf"
        )

        best_state = None

        epochs_without_improvement = 0

        self.model.train()

        for epoch in range(
            self.epochs
        ):

            optimizer.zero_grad()

            output = self.model(
                X_tensor,
                edge_index,
                edge_weight
            )

            loss = criterion(
                output,
                y_tensor
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=2.0
            )

            optimizer.step()

            current_loss = float(
                loss.item()
            )

            self.training_loss_.append(
                current_loss
            )

            scheduler.step(
                current_loss
            )

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------

            if (
                best_loss
                - current_loss
                > self.min_delta
            ):

                best_loss = current_loss

                best_state = copy.deepcopy(
                    self.model.state_dict()
                )

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1

            # -------------------------------------------------
            # Display training information
            # -------------------------------------------------

            if self.verbose and (
                epoch == 0
                or (epoch + 1) % 20 == 0
                or epoch == self.epochs - 1
            ):

                current_lr = (
                    optimizer.param_groups[0]["lr"]
                )

                print(
                    f"APPNP Epoch "
                    f"[{epoch + 1}/{self.epochs}] "
                    f"Loss: {current_loss:.6f} "
                    f"LR: {current_lr:.6f}"
                )

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------

            if (
                epochs_without_improvement
                >= self.patience
            ):

                if self.verbose:

                    print(
                        f"Early stopping at epoch "
                        f"{epoch + 1}"
                    )

                break

        # -----------------------------------------------------
        # Restore best model
        # -----------------------------------------------------

        if best_state is not None:

            self.model.load_state_dict(
                best_state
            )

        self.model.eval()

        if self.verbose:

            print(
                "APPNP training completed."
            )

        return self

    # =========================================================
    # PREDICT PROBABILITY
    # =========================================================

    def predict_proba(
        self,
        X
    ):

        if self.model is None:

            raise RuntimeError(
                "APPNP model has not been trained. "
                "Call fit() first."
            )

        X = np.asarray(
            X,
            dtype=np.float32
        )

        if X.ndim != 2:

            raise ValueError(
                "X must be a 2-dimensional array."
            )

        X_scaled = (
            self.scaler.transform(
                X
            )
        )

        # -----------------------------------------------------
        # Combine training and test features for the graph
        # -----------------------------------------------------

        combined_X = np.vstack(
            [
                self.X_train,
                X
            ]
        )

        combined_scaled = (
            self.scaler.transform(
                combined_X
            )
        )

        (
            edge_index,
            edge_weight
        ) = self.build_knn_graph(
            combined_scaled
        )

        combined_tensor = torch.tensor(
            combined_scaled,
            dtype=torch.float32,
            device=self.device
        )

        self.model.eval()

        with torch.no_grad():

            output = self.model(
                combined_tensor,
                edge_index,
                edge_weight
            )

            probabilities = F.softmax(
                output,
                dim=1
            )

        test_start = len(
            self.X_train
        )

        test_probabilities = (
            probabilities[
                test_start:
            ]
        )

        return (
            test_probabilities
            .cpu()
            .numpy()
        )

    # =========================================================
    # PREDICT
    # =========================================================

    def predict(
        self,
        X
    ):

        probabilities = (
            self.predict_proba(
                X
            )
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        return predictions

    # =========================================================
    # DECISION FUNCTION
    # =========================================================

    def decision_function(
        self,
        X
    ):

        return self.predict_proba(
            X
        )

    # =========================================================
    # SAVE MODEL
    # =========================================================

    def save_model(
        self,
        path
    ):

        if self.model is None:

            raise RuntimeError(
                "APPNP model has not been trained."
            )

        directory = os.path.dirname(
            path
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        checkpoint = {

            "model_state_dict":
                self.model.state_dict(),

            "scaler":
                self.scaler,

            "classes_":
                self.classes_,

            "n_features_":
                self.n_features_,

            "hidden_dim":
                self.hidden_dim,

            "output_dim":
                self.output_dim,

            "k":
                self.k,

            "alpha":
                self.alpha,

            "propagation_steps":
                self.propagation_steps,

            "learning_rate":
                self.learning_rate,

            "epochs":
                self.epochs,

            "weight_decay":
                self.weight_decay,

            "dropout":
                self.dropout,

            "random_state":
                self.random_state,

            "patience":
                self.patience,

            "min_delta":
                self.min_delta,

            "class_weights_":
                self.class_weights_
        }

        torch.save(
            checkpoint,
            path
        )

        print(
            f"APPNP model saved successfully: {path}"
        )

    # =========================================================
    # LOAD MODEL
    # =========================================================

    def load_model(
        self,
        path
    ):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False
        )

        self.scaler = (
            checkpoint["scaler"]
        )

        self.classes_ = (
            checkpoint["classes_"]
        )

        self.n_features_ = (
            checkpoint["n_features_"]
        )

        self.hidden_dim = (
            checkpoint["hidden_dim"]
        )

        self.output_dim = (
            checkpoint["output_dim"]
        )

        self.k = (
            checkpoint["k"]
        )

        self.alpha = (
            checkpoint["alpha"]
        )

        self.propagation_steps = (
            checkpoint["propagation_steps"]
        )

        if "learning_rate" in checkpoint:

            self.learning_rate = (
                checkpoint["learning_rate"]
            )

        if "epochs" in checkpoint:

            self.epochs = (
                checkpoint["epochs"]
            )

        if "weight_decay" in checkpoint:

            self.weight_decay = (
                checkpoint["weight_decay"]
            )

        if "dropout" in checkpoint:

            self.dropout = (
                checkpoint["dropout"]
            )

        if "random_state" in checkpoint:

            self.random_state = (
                checkpoint["random_state"]
            )

        if "patience" in checkpoint:

            self.patience = (
                checkpoint["patience"]
            )

        if "min_delta" in checkpoint:

            self.min_delta = (
                checkpoint["min_delta"]
            )

        if "class_weights_" in checkpoint:

            self.class_weights_ = (
                checkpoint["class_weights_"]
            )

        # -----------------------------------------------------
        # Recreate neural network
        # -----------------------------------------------------

        self.model = self.APPNPNet(
            input_dim=self.n_features_,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            alpha=self.alpha,
            propagation_steps=self.propagation_steps,
            dropout=self.dropout
        ).to(
            self.device
        )

        self.model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        self.model.eval()

        print(
            f"APPNP model loaded successfully: {path}"
        )