# 20240822 Combined training and testing in one code, using MACCIC2012 data
# Only kept the first 8 columns

import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import time
import torch.nn as nn
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import collections
from collections import Counter
from sklearn.metrics.cluster import v_measure_score
from sklearn.preprocessing import MinMaxScaler
import math
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score
from kneed import KneeLocator
import torch.nn.functional as F
from sklearn.metrics import normalized_mutual_info_score


# Define autoencoder model
class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, z_dim, encoding_dim, dropout_prob=0.5):
        super(SimpleAutoencoder, self).__init__()

        # Encoder part
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, z_dim),  # First fully connected layer, reduces input to encoding dimension
            nn.ReLU(True),  # Use ReLU activation function
            nn.Linear(z_dim, encoding_dim),  # First fully connected layer, reduces input to encoding dimension
            nn.ReLU(True)  # Use ReLU activation function
        )

        # Decoder part
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, z_dim),  # Second fully connected layer, restores from encoding dimension to original input dimension
            nn.ReLU(True),
            nn.Linear(z_dim, input_dim),  # First fully connected layer, reduces input to encoding dimension
            nn.Sigmoid()  # Output layer uses Sigmoid, making output values between 0-1, suitable for data reconstruction
        )

    def forward(self, x):
        x = self.encoder(x)
        y = self.decoder(x)
        return y, x


# ==================== 1. Autoencoder model remains unchanged ====================
class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, z_dim, encoding_dim, dropout_prob=0.5):
        super(SimpleAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, z_dim),
            nn.ReLU(True),
            nn.Linear(z_dim, encoding_dim),
            nn.ReLU(True)
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, z_dim),
            nn.ReLU(True),
            nn.Linear(z_dim, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded

    def encode(self, x):
        return self.encoder(x)

# ==================== 2. Added DEC clustering layer ====================
class ClusteringLayer(nn.Module):
    def __init__(self, n_clusters=10, input_dim=10, alpha=1.0):
        super(ClusteringLayer, self).__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        # Initialize cluster centers (learnable parameters)
        self.cluster_centers = nn.Parameter(torch.randn(n_clusters, input_dim))

    def forward(self, inputs):
        q = self.soft_assign(inputs)
        return q

    def soft_assign(self, inputs):
        """
        Calculate soft assignment: q_ij = (1 + ||z_i - μ_j||²/α)^(-(α+1)/2) / Σ
        """
        q = 1.0 / (1.0 + (torch.sum((inputs.unsqueeze(1) - self.cluster_centers) ** 2, dim=2) / self.alpha))
        q = q ** (self.alpha + 1.0) / 2.0
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q

    def update_centers(self, new_centers):
        """Update cluster centers externally (e.g., initialized with K-Means)"""
        self.cluster_centers.data = torch.tensor(new_centers, dtype=torch.float32).to(self.cluster_centers.device)

# ==================== 3. DEC model wrapper ====================
class DEC(nn.Module):
    def __init__(self, autoencoder, n_clusters, input_dim):
        super(DEC, self).__init__()
        self.autoencoder = autoencoder
        self.clustering_layer = ClusteringLayer(n_clusters, input_dim)

    def forward(self, x, fir_pred_label=None):
        _, z = self.autoencoder(x)

        # If fir_pred_label is provided, concatenate along feature dimension (last dimension)
        if fir_pred_label is not None:
            # Ensure dimension match: fir_pred_label should be (B, C)
            if fir_pred_label.dim() == 1:
                fir_pred_label = fir_pred_label.unsqueeze(-1)  # (B,) -> (B, 1)
            # Concatenate along feature dimension: (B, H) + (B, C) -> (B, H + C)
            z = torch.cat([z, fir_pred_label], dim=-1)

        q = self.clustering_layer(z)
        return z, q

    def encode(self, x):
        return self.autoencoder.encode(x)

# ==================== 4. Target distribution P calculation ====================
def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.T / weight.sum(1)).T


class FeatureWeightedMSELoss(nn.Module):
    def __init__(self, weights):
        """
        Args:
            weights: 1D tensor, length = number of features (D), each element is the weight of corresponding feature
        """
        super(FeatureWeightedMSELoss, self).__init__()
        self.register_buffer('weights', weights)  # Register as buffer, moves with model (CPU/GPU)

    def forward(self, recon, target):
        """
        Args:
            recon: reconstruction output, shape (B, D)
            target: real input, shape (B, D)
        Returns:
            scalar loss
        """
        loss = (recon - target) ** 2           # (B, D)
        loss = loss * self.weights             # (B, D), weighted by features
        return loss.mean()                     # Average over all samples and features


# Compare predicted labels with true labels
def seek_true_label(pre_label, true_label):
    for i in set(pre_label):
        index = np.where(pre_label == i)[0]
        x = true_label[index]
        # Find all unique categories and their counts
        unique_categories, counts = np.unique(x, return_counts=True)
        # Calculate frequency (proportion) of each category
        category_frequencies = counts / len(x)
        print(f"Cluster {i} total data count: {len(x)}, proportions:")
        print("Categories:", unique_categories)
        print("Frequencies:", category_frequencies)


# Calculate purity
def calculate_purity(pre_label, true_label):
    purity = 0
    unique_clusters = set(pre_label)  # Get all cluster categories
    for i in unique_clusters:
        index = np.where(pre_label == i)[0]
        x = true_label[index]
        counter = collections.Counter(x)
        most_common_element, max_count = counter.most_common(1)[0]
        purity = purity + max_count / len(pre_label)
    return purity

# Calculate F-score
def calculate_macro_f1(pre_label, true_label):
    counter = collections.Counter(pre_label)
    unique_labels = set(true_label)
    F1 = 0
    for i in unique_labels:
        index = np.where(true_label == i)[0]
        x = pre_label[index]
        nt = len(x)
        unique_clu = set(x)
        f_list = []
        for j in unique_clu:
            nc = counter[j]
            index = np.where(x == j)[0]
            y = x[index]
            ntc = len(y)
            recall = ntc / nt
            precision = ntc / nc
            F = 2 * recall * precision / (recall + precision)
            f_list.append(F)
        F_max = max(f_list)
        F1 = F1 + F_max * nt
    return F1 / len(pre_label)


def extract_prefixes(strings):
    # Use list comprehension to extract parts before underscore in each string
    prefixes = [s.split('_')[0] for s in strings]
    return prefixes


def entropy(labels):
    """ Calculate entropy of label set. """
    if not labels.size:
        return 0

    # Convert labels to integer type
    unique_labels, labels = np.unique(labels, return_inverse=True)
    counts = np.bincount(labels)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log(probs))


def mutual_information(true_labels, cluster_labels):
    """ Calculate mutual information between true labels and cluster labels. """
    # Convert true labels to integer type
    unique_true_labels, true_labels = np.unique(true_labels, return_inverse=True)

    # Cluster labels are already integer type, no conversion needed
    joint_counts = np.histogram2d(true_labels, cluster_labels)[0]
    joint_probs = joint_counts / joint_counts.sum()
    mi = 0
    for i in range(joint_probs.shape[0]):
        for j in range(joint_probs.shape[1]):
            if joint_probs[i, j] > 0:
                mi += joint_probs[i, j] * np.log(
                    joint_probs[i, j] / (np.sum(joint_probs[i, :]) * np.sum(joint_probs[:, j])))
    return mi


# Calculate Rand index
def calculate_ari(true_labels, cluster_labels):
    # Convert string labels to integer labels
    unique_true_labels = np.unique(true_labels)
    label_to_int = {label: i for i, label in enumerate(unique_true_labels)}
    int_true_labels = np.array([label_to_int[label] for label in true_labels])

    # If cluster labels are also strings, convert to integers
    if isinstance(cluster_labels[0], str):
        unique_cluster_labels = np.unique(cluster_labels)
        cluster_label_to_int = {label: i for i, label in enumerate(unique_cluster_labels)}
        int_cluster_labels = np.array([cluster_label_to_int[label] for label in cluster_labels])
    else:
        int_cluster_labels = cluster_labels

    # Calculate ARI
    ari = adjusted_rand_score(int_true_labels, int_cluster_labels)
    return ari

def restore_from_hex_data(df_hex):
    """
    Restore DataFrame containing 'label' and 'data' columns to original numerical format (decimal)
    - Only keep first 32 hexadecimal values
    - Pad with 0 if less than 32
    - Truncate if more than 32
    """
    if 'label' not in df_hex.columns or 'data' not in df_hex.columns:
        raise ValueError("Input DataFrame must contain 'label' and 'data' columns")

    def hex_to_decimal(hex_str):
        cleaned = str(hex_str).strip().lower()
        if cleaned == 'nan' or cleaned == '' or cleaned == '-' or cleaned == 'null':
            return 0
        try:
            return int(cleaned, 16)
        except ValueError:
            print(f"Warning: Unable to parse hexadecimal value '{cleaned}', replaced with 0")
            return 0

    restored_rows = []
    for data_str in df_hex['data']:
        if pd.isna(data_str):  # If data is NaN
            decimal_row = [0] * 32
        else:
            hex_values = str(data_str).split()
            # Only take first 32
            hex_values = hex_values[:32]
            # Convert to decimal
            decimal_row = [hex_to_decimal(h) for h in hex_values]
            # Pad with 0 if less than 32
            decimal_row += [0] * (32 - len(decimal_row))
        restored_rows.append(decimal_row)

    # Create 32 columns: '0' to '31'
    column_names = [str(i) for i in range(32)]
    df_restored = pd.DataFrame(restored_rows, columns=column_names)

    # Insert label column
    df_restored.insert(0, 'label', df_hex['label'].values)

    return df_restored

if __name__ == "__main__":
    # Hyperparameter selection

    byte_num = 32
    num_epochs = 6
    min_protrol = 0.06
    max_protrol = 0.5
    min_protrol_species = 0.05

    # Training settings
    batch_size = 64
    pretrain_epochs = 50
    finetune_epochs = 50
    study_rate = 0.005

    modbus_num = 1250
    ais_3_num = 1250
    ais_5_num = 1250
    ais_18_num = 1250
    ais_24a_num = 1250
    http_get_num = 1250
    http_400_num = 1250
    dhcp_num = 1250

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df_1 = pd.read_csv(r'Dataset 1\Modbus_payloads.csv', dtype=str).sample(
        modbus_num).reset_index(drop=True).iloc[:, :byte_num + 1].fillna(0)  # dataset name.
    df_2 = pd.read_csv(r'Dataset 1\ais_3.csv', dtype=str).sample(
        ais_3_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_3 = pd.read_csv(r'Dataset 1\ais_5.csv', dtype=str).sample(
        ais_5_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_4 = pd.read_csv(r'Dataset 1\ais_18.csv', dtype=str).sample(
        ais_18_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_5 = pd.read_csv(r'Dataset 1\ais_24A.csv', dtype=str).sample(
        ais_24a_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_6 = pd.read_csv(r'Dataset 1\http_GET_payloads.csv', dtype=str).sample(
        http_get_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_7 = pd.read_csv(r'Dataset 1\http_400_payloads.csv', dtype=str).sample(
        http_400_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.
    df_8 = pd.read_csv(r'Dataset 1\dhcp_request_payloads.csv', dtype=str).sample(
        dhcp_num).reset_index(drop=True).iloc[:, :byte_num + 1]  # dataset name.

    df_0_16 = pd.concat([df_1, df_2, df_3, df_4, df_5, df_6, df_7, df_8], axis=0, ignore_index=True)
    df_0 = restore_from_hex_data(df_0_16)

    data_len = df_0.shape[0]
    fir_num_weight = [modbus_num/data_len, (ais_3_num+ais_5_num+ais_18_num+ais_24a_num)/data_len, (http_get_num+http_400_num)/data_len, dhcp_num/data_len]
    sec_num_weight = [modbus_num/data_len, ais_3_num/data_len, ais_5_num/data_len, ais_18_num/data_len, ais_24a_num/data_len, http_get_num/data_len, http_400_num/data_len, dhcp_num/data_len]

    sec_true_label = df_0['label'].values
    fir_true_label = np.array(extract_prefixes(sec_true_label))
    numpy_data = np.array(df_0.drop('label', axis=1)).astype(int)
    data_num = numpy_data.shape[0]

    # Define noise parameters
    mean = 0  # Noise mean
    std_dev = 1  # Noise standard deviation
    # Generate Gaussian noise with same shape as data
    noise = np.random.normal(mean, std_dev, numpy_data.shape)
    # Add noise to original data
    noisy_numpy_data = numpy_data + noise

    # Initialize MinMaxScaler object
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(noisy_numpy_data)

    # Find frequent items and calculate weights for each column
    threshold_max = data_len * max_protrol
    threshold_min = data_len * min_protrol
    weight_list = []
    weight_num_list = []
    weight_elem_list = [[] for _ in range(byte_num)]
    for i in range(numpy_data.shape[1]):
        total_num = 0
        weight_num = 0
        unique_elements, counts = np.unique(numpy_data[:, i], return_counts=True)
        if unique_elements[0] == 0:
            unique_elements = np.delete(unique_elements, 0)
            counts = np.delete(counts, 0)
        # Only keep elements with count above threshold
        mask = (counts >= threshold_min) & (counts <= threshold_max)
        filtered_elements = unique_elements[mask]
        filtered_counts = counts[mask]
        for elem, count in zip(filtered_elements, filtered_counts):
            total_num = total_num + count
            weight_elem_list[i].append(elem)
            weight_num = weight_num + 1
        weight_list.append(total_num)
        weight_num_list.append(weight_num)
    zero_array = np.zeros((numpy_data.shape[0], numpy_data.shape[1]))
    for i in range(numpy_data.shape[1]):
        for j in range(numpy_data.shape[0]):
            if numpy_data[j][i] in weight_elem_list[i]:
                zero_array[j][i] = 1

    fre_weight_np = np.array(weight_list) / data_len
    num_weight_np = np.array(weight_num_list) / np.max(np.array(weight_num_list))

    fre_weight = torch.from_numpy(fre_weight_np)
    num_weight = torch.from_numpy(num_weight_np)

    fre_weight = fre_weight / fre_weight.sum()
    num_weight = num_weight / num_weight.sum()

    # Get indices of top 8 values (unordered)
    fre_weight_top_8_indices = np.argpartition(fre_weight, -8)[-8:]
    num_weight_top_8_indices = np.argpartition(num_weight, -8)[-8:]

    fir_criterion = FeatureWeightedMSELoss(fre_weight).to(device)
    sec_criterion = FeatureWeightedMSELoss(num_weight).to(device)

    class_f = []
    class_accuracies = []

    # Record start time
    start_time = time.time()

    data_num = scaled_data.shape[0]
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(scaled_data)

    fre_data = np.zeros_like(scaled_data)
    fre_data[:, fre_weight_top_8_indices] = scaled_data[:, fre_weight_top_8_indices]
    num_data = np.zeros_like(scaled_data)
    num_data[:, num_weight_top_8_indices] = scaled_data[:, num_weight_top_8_indices]

    fre_data_tensor = torch.tensor(fre_data, dtype=torch.float32).to(device)
    num_data_tensor = torch.tensor(num_data, dtype=torch.float32).to(device)

    # ========== Stage 1: Pretrain autoencoder ==========
    print("Stage 1: Pretraining Autoencoder...")
    fir_ae_model = SimpleAutoencoder(byte_num, int(byte_num/2), int(byte_num/4)).to(device)
    optimizer = optim.Adam(fir_ae_model.parameters(), lr=study_rate)

    for epoch in range(pretrain_epochs):
        total_loss = 0
        for i in range(0, data_num, batch_size):
            batch = fre_data_tensor[i:i+batch_size]
            optimizer.zero_grad()
            recon, _ = fir_ae_model(batch)
            loss = fir_criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Pretrain Epoch {epoch+1}/{pretrain_epochs}, Loss: {total_loss:.4f}")

    print("Stage 2: Estimating optimal number of clusters using Elbow Method...")

    # Extract features using pretrained autoencoder
    fir_ae_model.eval()
    with torch.no_grad():
        features = fir_ae_model.encode(fre_data_tensor).cpu().numpy()

    # Try different cluster numbers
    k_range = range(2, 11)  # For example, try 2 to 10 clusters
    inertias = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, n_init=20, random_state=42)
        kmeans.fit(features)
        inertias.append(kmeans.inertia_)  # Get within-cluster sum of squares (SSE)

    # Use kneed to automatically detect "elbow point"
    kl = KneeLocator(k_range, inertias, curve="convex", direction="decreasing")
    elbow_k = kl.elbow

    desired_min_clusters = 4

    if elbow_k is not None and elbow_k >= desired_min_clusters:
        n_clusters = elbow_k
    else:
        n_clusters = desired_min_clusters

    # Use selected k for KMeans clustering to initialize DEC
    kmeans_final = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    kmeans_final.fit(features)

    y_pred = kmeans_final.labels_

    # Build DEC model
    fir_dec_model = DEC(fir_ae_model, n_clusters=n_clusters, input_dim=int(byte_num/4)).to(device)
    # Update clustering layer centers
    fir_dec_model.clustering_layer.update_centers(kmeans_final.cluster_centers_)

    print(f"DEC model initialized with {n_clusters} clusters.")

    # ========== Stage 3: Fine-tune DEC model (KL Loss) ==========
    print("Stage 3: Fine-tuning DEC with KL Loss...")
    optimizer = optim.Adam(fir_dec_model.parameters(), lr=study_rate)

    for epoch in range(finetune_epochs):
        # Extract current features
        fir_dec_model.eval()
        with torch.no_grad():
            _, q = fir_dec_model(fre_data_tensor)
            p = target_distribution(q.data.cpu().numpy())  # Calculate target distribution
            p = torch.tensor(p, dtype=torch.float32).to(device)

        # Switch to training mode
        fir_dec_model.train()
        total_kl_loss = 0
        for i in range(0, data_num, batch_size):
            batch = fre_data_tensor[i:i + batch_size]
            _, q_batch = fir_dec_model(batch)
            p_batch = p[i:i + batch_size]
            # KL divergence loss
            kl_loss = F.kl_div(q_batch.log(), p_batch, reduction='batchmean')
            optimizer.zero_grad()
            kl_loss.backward()
            optimizer.step()
            total_kl_loss += kl_loss.item()
        print(f"Fine-tune Epoch {epoch + 1}/{finetune_epochs}, KL Loss: {total_kl_loss:.4f}")

    # ========== Cluster result evaluation ==========
    fir_dec_model.eval()
    with torch.no_grad():
        _, q_final = fir_dec_model(fre_data_tensor)
        fir_pred_label = torch.argmax(q_final, dim=1).cpu().numpy()

    # ========== Print performance metrics ==========
    print(f"DEC Final V-Measure: {v_measure_score(fir_true_label, fir_pred_label):.4f}")
    print(f"DEC Final NMI: {normalized_mutual_info_score(fir_true_label, fir_pred_label):.4f}")

    # ========== Save model ==========
    torch.save(fir_dec_model.state_dict(), 'saved_model\dataset1_first_model.pth')
    print("DEC model saved.")

    # Get one-hot encoding of coarse clustering
    # After first layer clustering, get fir_pred_label (shape: [N,])
    num_fir_clusters = len(np.unique(fir_pred_label))
    fir_pred_label_onehot = F.one_hot(torch.tensor(fir_pred_label), num_classes=num_fir_clusters).float().to(device)
    # shape: [N, num_fir_clusters]

    # ========== Stage 1: Pretrain autoencoder ==========
    print("Stage 1: Pretraining Autoencoder...")
    sec_ae_model = SimpleAutoencoder(byte_num, int(byte_num/2), int(byte_num/4)).to(device)
    optimizer = optim.Adam(sec_ae_model.parameters(), lr=study_rate)

    for epoch in range(pretrain_epochs):
        total_loss = 0
        for i in range(0, data_num, batch_size):
            batch = num_data_tensor[i:i + batch_size]
            optimizer.zero_grad()
            recon, _ = sec_ae_model(batch)
            loss = fir_criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Pretrain Epoch {epoch + 1}/{pretrain_epochs}, Loss: {total_loss:.4f}")

    print("Stage 2: Estimating optimal number of clusters using Elbow Method...")

    # Extract features using pretrained autoencoder
    sec_ae_model.eval()
    with torch.no_grad():
        features = sec_ae_model.encode(num_data_tensor).cpu().numpy()

    # Try different cluster numbers
    k_range = range(15, 20)
    inertias = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, n_init=20, random_state=42)
        kmeans.fit(features)
        inertias.append(kmeans.inertia_)

    # Use kneed to automatically detect "elbow point"
    kl = KneeLocator(k_range, inertias, curve="convex", direction="decreasing")
    elbow_k = kl.elbow

    desired_min_clusters = 15

    if elbow_k is not None and elbow_k >= desired_min_clusters:
        n_clusters = elbow_k
    else:
        n_clusters = desired_min_clusters

    # Use selected k for KMeans clustering to initialize DEC
    kmeans_final = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    kmeans_final.fit(features)
    y_pred = kmeans_final.labels_

    # Build DEC model
    input_dim_with_fir = int(byte_num / 4) + num_fir_clusters
    sec_dec_model = DEC(sec_ae_model, n_clusters=n_clusters, input_dim=input_dim_with_fir).to(device)
    # Update clustering layer centers
    sec_dec_model.clustering_layer.update_centers(kmeans_final.cluster_centers_)

    print(f"DEC model initialized with {n_clusters} clusters.")

    # Extract features after second stage pretraining (8-dimensional)
    sec_ae_model.eval()
    with torch.no_grad():
        features = sec_ae_model.encode(num_data_tensor).cpu().numpy()  # shape: (N, 8)

    # Cluster on 8-dimensional features using KMeans
    kmeans_final = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    kmeans_final.fit(features)
    y_pred = kmeans_final.labels_

    # Construct extended cluster centers:
    original_centers = kmeans_final.cluster_centers_  # [K, 8]
    zeros_padding = np.zeros((n_clusters, num_fir_clusters))  # [K, 5]
    extended_centers = np.hstack([original_centers, zeros_padding])  # [K, 13]

    # Build DEC model
    total_input_dim = int(byte_num / 4) + num_fir_clusters
    sec_dec_model = DEC(sec_ae_model, n_clusters=n_clusters, input_dim=total_input_dim).to(device)

    # Update cluster centers
    sec_dec_model.clustering_layer.update_centers(extended_centers)  # ✅ Correct dimension

    # ========== Stage 3: Fine-tune DEC model (KL Loss) ==========
    print("Stage 3: Fine-tuning DEC with KL Loss...")
    optimizer = optim.Adam(sec_dec_model.parameters(), lr=study_rate)

    for epoch in range(finetune_epochs):
        # Extract current features
        sec_dec_model.eval()
        with torch.no_grad():
            _, q = sec_dec_model(num_data_tensor, fir_pred_label=fir_pred_label_onehot)
            p = target_distribution(q.data.cpu().numpy())  # Calculate target distribution
            p = torch.tensor(p, dtype=torch.float32).to(device)

        # Switch to training mode
        sec_dec_model.train()
        total_kl_loss = 0
        for i in range(0, data_num, batch_size):
            batch = num_data_tensor[i:i + batch_size]
            batch_fir_label = fir_pred_label_onehot[i:i + batch_size]
            _, q_batch = sec_dec_model(batch, fir_pred_label=batch_fir_label)
            p_batch = p[i:i + batch_size]
            # KL divergence loss
            kl_loss = F.kl_div(q_batch.log(), p_batch, reduction='batchmean')
            optimizer.zero_grad()
            kl_loss.backward()
            optimizer.step()
            total_kl_loss += kl_loss.item()
        print(f"Fine-tune Epoch {epoch + 1}/{finetune_epochs}, KL Loss: {total_kl_loss:.4f}")

    # ========== Cluster result evaluation ==========
    sec_dec_model.eval()
    with torch.no_grad():
        _, q_final = sec_dec_model(num_data_tensor, fir_pred_label=fir_pred_label_onehot)
        sec_pred_label = torch.argmax(q_final, dim=1).cpu().numpy()

    # ========== Print performance metrics ==========
    print(f"DEC Final Purity: {calculate_purity(sec_pred_label, sec_true_label):.4f}")
    print(f"DEC Final NMI: {normalized_mutual_info_score(sec_true_label, sec_pred_label):.4f}")

    # ========== Save model ==========
    torch.save(sec_dec_model.state_dict(), 'saved_model\dataset1_second_model.pth')
    print("DEC model saved.")