# 更多代码后续公布
import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


def l2_normalize_np(x, axis=1, eps=1e-8):
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (norm + eps)


def topk_incidence_from_features(features, k=20):
    """
    Similarity-based view:
    each miRNA forms one hyperedge with its top-k similar neighbors.
    Used for sequence similarity and functional similarity views.
    """
    n = features.shape[0]
    k = min(k, n - 1)

    x = l2_normalize_np(features.astype(np.float32), axis=1)
    sim = np.matmul(x, x.T)
    np.fill_diagonal(sim, -np.inf)

    h = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        nn_idx = np.argpartition(-sim[i], kth=k - 1)[:k]
        nodes = np.concatenate(([i], nn_idx))
        h[nodes, i] = 1.0

    return h


def incidence_from_association(assoc_matrix, min_size=2):
    """
    Association-based view:
    each disease or mRNA forms one hyperedge.
    miRNAs sharing the same disease or target mRNA are connected.
    """
    assoc = np.asarray(assoc_matrix)
    assoc = (assoc > 0).astype(np.float32)

    edge_size = assoc.sum(axis=0)
    valid_edges = edge_size >= min_size

    h = assoc[:, valid_edges]

    if h.shape[1] == 0:
        raise ValueError("No valid hyperedges are generated from the association matrix.")

    return h


def incidence_to_propagation_matrix(h, eps=1e-8):
    """
    G = Dv^(-1/2) H De^(-1) H^T Dv^(-1/2)
    """
    h = h.astype(np.float32)

    de = h.sum(axis=0)
    valid_edges = de > 0
    h = h[:, valid_edges]
    de = h.sum(axis=0)

    dv = h.sum(axis=1)

    inv_de = 1.0 / (de + eps)
    inv_dv_sqrt = 1.0 / np.sqrt(dv + eps)

    g = (inv_dv_sqrt[:, None] * h) @ (inv_de[:, None] * h.T)
    g = g * inv_dv_sqrt[None, :]

    return g.astype(np.float32)


def read_matrix_flexible(path, expected_rows=None):
    """
    Reads feature or association matrices.
    It first tries header=None, then tries index_col=0.
    """
    if not os.path.exists(path):
        return None

    mat = pd.read_csv(path, header=None).values

    if expected_rows is not None and mat.shape[0] != expected_rows:
        mat = pd.read_csv(path, index_col=0).values

    if expected_rows is not None and mat.shape[0] != expected_rows:
        raise ValueError(f"{path} has {mat.shape[0]} rows, expected {expected_rows}.")

    return mat.astype(np.float32)


class HGCNLayer(tf.keras.layers.Layer):
    def __init__(self, out_dim, activation="relu", name=None):
        super().__init__(name=name)
        self.proj = tf.keras.layers.Dense(out_dim, use_bias=False)
        self.activation = tf.keras.activations.get(activation)

    def call(self, x, g):
        x = tf.matmul(g, x)
        x = self.proj(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class BioRelMiLoc(tf.keras.Model):
    def __init__(self, view_dims, hidden_dim=128, embed_dim=64, num_classes=7):
        super().__init__()

        self.num_views = len(view_dims)

        self.view_encoders = [
            HGCNLayer(hidden_dim, activation="relu", name=f"hgcn_view_{i}")
            for i in range(self.num_views)
        ]

        self.view_projectors = [
            tf.keras.layers.Dense(embed_dim, activation="relu", name=f"project_view_{i}")
            for i in range(self.num_views)
        ]

        self.view_logits = self.add_weight(
            name="adaptive_view_logits",
            shape=(self.num_views,),
            initializer="zeros",
            trainable=True
        )

        self.fusion_mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
        ])

        self.classifier = tf.keras.layers.Dense(num_classes, activation="sigmoid")

    def call(self, features_by_view, graphs_by_view, training=False):
        z_views = []

        for i in range(self.num_views):
            z = self.view_encoders[i](features_by_view[i], graphs_by_view[i])
            z = self.view_projectors[i](z)
            z_views.append(z)

        weights = tf.nn.softmax(self.view_logits)
        z_h = tf.add_n([weights[i] * z_views[i] for i in range(self.num_views)])

        z_concat = tf.concat(z_views + [z_h], axis=1)
        z_final = self.fusion_mlp(z_concat, training=training)
        y_pred = self.classifier(z_final)

        return y_pred, z_final, weights


def prediction_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce)


def label_guided_contrastive_loss(z, y, temperature=0.5, eps=1e-8):
    """
    Label-guided contrastive learning.
    Positive samples are miRNAs sharing at least one localization label.
    Negative samples are miRNAs sharing no localization label.
    """
    z = tf.math.l2_normalize(z, axis=1)
    y = tf.cast(y, tf.float32)

    batch_size = tf.shape(z)[0]

    sim = tf.matmul(z, z, transpose_b=True) / temperature
    sim = sim - tf.reduce_max(sim, axis=1, keepdims=True)

    logits_mask = 1.0 - tf.eye(batch_size)

    shared_label = tf.matmul(y, y, transpose_b=True)
    positive_mask = tf.cast(shared_label > 0, tf.float32) * logits_mask

    exp_logits = tf.exp(sim) * logits_mask
    log_prob = sim - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True) + eps)

    pos_count = tf.reduce_sum(positive_mask, axis=1)
    valid_anchor = tf.cast(pos_count > 0, tf.float32)

    mean_log_prob_pos = tf.reduce_sum(positive_mask * log_prob, axis=1) / (pos_count + eps)

    loss = -tf.reduce_sum(valid_anchor * mean_log_prob_pos) / (tf.reduce_sum(valid_anchor) + eps)
    return loss


def build_graph_for_view(view_name, feature_matrix, k=20, assoc_matrix=None):
    if view_name in ["disease", "mrna"] and assoc_matrix is not None:
        h = incidence_from_association(assoc_matrix)
    else:
        h = topk_incidence_from_features(feature_matrix, k=k)

    g = incidence_to_propagation_matrix(h)
    return g


def scale_view_by_train(feature_matrix, train_idx):
    scaler = StandardScaler()
    scaler.fit(feature_matrix[train_idx])
    return scaler.transform(feature_matrix).astype(np.float32)


def safe_auc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_score)


def safe_aupr(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return average_precision_score(y_true, y_score)


if __name__ == "__main__":
    k = 20
    tau = 0.5
    alpha = 0.08
    beta = 0.07
    epochs = 200
    patience = 20
    learning_rate = 1e-3
    num_classes = 7

    class_name = [
        "Cytoplasm",
        "Exosome",
        "Nucleolus",
        "Nucleus",
        "Extracellular vesicle",
        "Microvesicle",
        "Mitochondrion"
    ]

    seq_feature_path = "../feature/miRNA_seq_feature_64.csv"
    disease_feature_path = "../feature/hgcn_feature_disease_0.8_128_0.01.csv"
    mrna_feature_path = "../feature/hgcn_feature_mRNA_0.8_128_0.01.csv"
    func_feature_path = "../feature/hgcn_feature_func_0.8_128_0.01.csv"

    disease_assoc_path = "../dataset/miRNA_disease_association.csv"
    mrna_assoc_path = "../dataset/miRNA_mRNA_association.csv"
    label_path = "../dataset/miRNA_localization.csv"

    df_seq_feature = pd.read_csv(seq_feature_path, index_col="Index")
    seq_feature = df_seq_feature.values.astype(np.float32)

    disease_feature = pd.read_csv(disease_feature_path, header=None).values.astype(np.float32)
    mrna_feature = pd.read_csv(mrna_feature_path, header=None).values.astype(np.float32)

    n_samples = seq_feature.shape[0]

    func_feature = None
    if os.path.exists(func_feature_path):
        func_feature = pd.read_csv(func_feature_path, header=None).values.astype(np.float32)
    else:
        print("Warning: functional similarity view is missing. The current run uses 3 views only.")

    disease_assoc = read_matrix_flexible(disease_assoc_path, expected_rows=n_samples)
    mrna_assoc = read_matrix_flexible(mrna_assoc_path, expected_rows=n_samples)

    y = pd.read_csv(label_path, header=None).values.astype(np.float32)

    raw_features_by_view = []
    view_names = []

    raw_features_by_view.append(seq_feature)
    view_names.append("seq")

    raw_features_by_view.append(disease_feature)
    view_names.append("disease")

    if func_feature is not None:
        raw_features_by_view.append(func_feature)
        view_names.append("func")

    raw_features_by_view.append(mrna_feature)
    view_names.append("mrna")

    all_true_labels_by_class = {class_idx: [] for class_idx in range(num_classes)}
    all_pred_probs_by_class = {class_idx: [] for class_idx in range(num_classes)}

    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)

    for fold_idx, (train_val_idx, test_idx) in enumerate(kf.split(np.arange(n_samples)), start=1):
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.1,
            random_state=SEED + fold_idx,
            shuffle=True
        )

        scaled_features_by_view = [
            scale_view_by_train(x, train_idx)
            for x in raw_features_by_view
        ]

        graphs_by_view_np = []

        for view_name, x_view in zip(view_names, scaled_features_by_view):
            if view_name == "disease":
                g = build_graph_for_view(
                    view_name=view_name,
                    feature_matrix=x_view,
                    k=k,
                    assoc_matrix=disease_assoc
                )
            elif view_name == "mrna":
                g = build_graph_for_view(
                    view_name=view_name,
                    feature_matrix=x_view,
                    k=k,
                    assoc_matrix=mrna_assoc
                )
            else:
                g = build_graph_for_view(
                    view_name=view_name,
                    feature_matrix=x_view,
                    k=k,
                    assoc_matrix=None
                )

            graphs_by_view_np.append(g)

        features_tf = [tf.constant(x, dtype=tf.float32) for x in scaled_features_by_view]
        graphs_tf = [tf.constant(g, dtype=tf.float32) for g in graphs_by_view_np]
        labels_tf = tf.constant(y, dtype=tf.float32)

        train_idx_tf = tf.constant(train_idx, dtype=tf.int32)
        val_idx_tf = tf.constant(val_idx, dtype=tf.int32)

        model = BioRelMiLoc(
            view_dims=[x.shape[1] for x in scaled_features_by_view],
            hidden_dim=128,
            embed_dim=64,
            num_classes=num_classes
        )

        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        best_val_loss = np.inf
        best_weights = None
        wait = 0

        _ = model(features_tf, graphs_tf, training=False)

        for epoch in range(1, epochs + 1):
            with tf.GradientTape() as tape:
                y_pred_all, z_all, view_weights = model(features_tf, graphs_tf, training=True)

                y_train = tf.gather(labels_tf, train_idx_tf)
                pred_train = tf.gather(y_pred_all, train_idx_tf)
                z_train = tf.gather(z_all, train_idx_tf)

                lp = prediction_loss(y_train, pred_train)
                lconf = label_guided_contrastive_loss(z_train, y_train, temperature=tau)
                total_loss = alpha * lp + beta * lconf

            grads = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            y_pred_all_val, z_all_val, _ = model(features_tf, graphs_tf, training=False)

            y_val = tf.gather(labels_tf, val_idx_tf)
            pred_val = tf.gather(y_pred_all_val, val_idx_tf)
            z_val = tf.gather(z_all_val, val_idx_tf)

            val_lp = prediction_loss(y_val, pred_val)
            val_lconf = label_guided_contrastive_loss(z_val, y_val, temperature=tau)
            val_loss = alpha * val_lp + beta * val_lconf

            val_loss_value = float(val_loss.numpy())

            if val_loss_value < best_val_loss:
                best_val_loss = val_loss_value
                best_weights = copy.deepcopy(model.get_weights())
                wait = 0
            else:
                wait += 1

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Fold {fold_idx}, Epoch {epoch}, "
                    f"Lp={float(lp.numpy()):.4f}, "
                    f"Lconf={float(lconf.numpy()):.4f}, "
                    f"Loss={float(total_loss.numpy()):.4f}, "
                    f"ValLoss={val_loss_value:.4f}, "
                    f"ViewWeights={view_weights.numpy()}"
                )

            if wait >= patience:
                print(f"Fold {fold_idx}: early stopping at epoch {epoch}")
                break

        if best_weights is not None:
            model.set_weights(best_weights)

        y_pred_all, z_all, view_weights = model(features_tf, graphs_tf, training=False)
        y_pred_test = y_pred_all.numpy()[test_idx]
        y_test = y[test_idx]

        print(f"Fold {fold_idx} final view weights:", view_weights.numpy())

        for class_idx in range(num_classes):
            all_true_labels_by_class[class_idx].extend(y_test[:, class_idx])
            all_pred_probs_by_class[class_idx].extend(y_pred_test[:, class_idx])

    auc_scores = []
    aupr_scores = []

    print("\nPer-class results")
    for class_idx in range(num_classes):
        true_labels = np.array(all_true_labels_by_class[class_idx])
        pred_probs = np.array(all_pred_probs_by_class[class_idx])

        auc_score = safe_auc(true_labels, pred_probs)
        aupr_score = safe_aupr(true_labels, pred_probs)

        auc_scores.append(auc_score)
        aupr_scores.append(aupr_score)

        print(
            f"{class_name[class_idx]}: "
            f"AUC={auc_score:.4f}, AUPR={aupr_score:.4f}"
        )

    print(f"\nAverage AUC: {np.nanmean(auc_scores):.4f} ± {np.nanstd(auc_scores):.4f}")
    print(f"Average AUPR: {np.nanmean(aupr_scores):.4f} ± {np.nanstd(aupr_scores):.4f}")

    plt.figure(figsize=(10, 8))
    for class_idx in range(num_classes):
        true_labels = np.array(all_true_labels_by_class[class_idx])
        pred_probs = np.array(all_pred_probs_by_class[class_idx])

        if len(np.unique(true_labels)) < 2:
            continue

        fpr, tpr, _ = roc_curve(true_labels, pred_probs)
        auc_score = roc_auc_score(true_labels, pred_probs)
        plt.plot(fpr, tpr, label=f"{class_name[class_idx]} (AUC = {auc_score:.4f})")

    plt.title("ROC Curves for Each Class")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 8))
    for class_idx in range(num_classes):
        true_labels = np.array(all_true_labels_by_class[class_idx])
        pred_probs = np.array(all_pred_probs_by_class[class_idx])

        if len(np.unique(true_labels)) < 2:
            continue

        precision, recall, _ = precision_recall_curve(true_labels, pred_probs)
        aupr_score = average_precision_score(true_labels, pred_probs)
        plt.plot(recall, precision, label=f"{class_name[class_idx]} (AUPR = {aupr_score:.4f})")

    plt.title("Precision-Recall Curves for Each Class")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()