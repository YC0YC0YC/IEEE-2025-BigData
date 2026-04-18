import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import (
    RobertaTokenizer, 
    RobertaModel, 
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import warnings
from transformers import AutoTokenizer, AutoModel
import ast
import json
from collections import defaultdict
import random
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
OUTPUTS_DIR = ROOT / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# Set seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========================= Configuration =========================
class Config:
    # Data paths
    train_data_path = str(DATA_DIR / 'train_xiu.csv')

    # Model parameters
    model_local_dir = str(MODELS_DIR / 'mental')
    max_seq_length = 512
    max_posts = 5
    hidden_size = 768
    transformer_heads = 8
    transformer_layers = 3  # 增加层数
    dropout_rate = 0.3
    
    # 新增：特征融合参数
    use_statistical_features = True  # 使用统计特征
    statistical_features_dim = 64  # 统计特征维度
    
    # Training parameters
    batch_size = 8
    learning_rate_roberta = 2e-5
    learning_rate_transformer = 1e-4
    num_epochs = 20
    warmup_ratio = 0.1
    weight_decay = 0.01
    gradient_accumulation_steps = 2
    max_grad_norm = 1.0
    
    # 新增：学习率调度器选择
    scheduler_type = 'cosine'  # 'linear' or 'cosine'
    
    # K-Fold Cross Validation
    n_folds = 5
    
    # Labels
    num_classes = 4
    label_names = ['no_risk', 'ideation', 'behavior', 'attempt']
    
    # Early stopping
    patience = 5
    min_delta = 0.001
    
    # 新增：标签平滑
    label_smoothing = 0.1
    
    # 新增：混合精度训练
    use_amp = True  # 使用自动混合精度训练

# ========================= 数据增强 =========================
class TextAugmentation:
    """文本数据增强"""
    
    @staticmethod
    def random_deletion(text, p=0.1):
        """随机删除单词"""
        if len(text.split()) == 1:
            return text
        words = text.split()
        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)
        if len(new_words) == 0:
            return words[random.randint(0, len(words)-1)]
        return ' '.join(new_words)
    
    @staticmethod
    def random_swap(text, n=1):
        """随机交换单词位置"""
        words = text.split()
        for _ in range(n):
            if len(words) >= 2:
                idx1, idx2 = random.sample(range(len(words)), 2)
                words[idx1], words[idx2] = words[idx2], words[idx1]
        return ' '.join(words)

# ========================= Dataset =========================
class SuicideRiskDataset(Dataset):
    """改进的数据集类，支持数据增强和统计特征"""
    
    def __init__(self, data, tokenizer, config, augment=False):
        self.data = data
        self.tokenizer = tokenizer
        self.config = config
        self.augment = augment
        self.augmentor = TextAugmentation()
        
    def __len__(self):
        return len(self.data)
    
    def _augment_text(self, text):
        """应用文本增强"""
        if self.augment and random.random() < 0.3:  # 30%概率增强
            if random.random() < 0.5:
                text = self.augmentor.random_deletion(text)
            else:
                text = self.augmentor.random_swap(text)
        return text
    
    def _extract_statistical_features(self, posts):
        """提取统计特征"""
        features = []
        
        for post in posts:
            if pd.isna(post) or post == "" or post == "[EMPTY]":
                features.extend([0, 0, 0, 0])
            else:
                # 文本长度
                features.append(len(post))
                # 单词数
                features.append(len(post.split()))
                # 感叹号数量
                features.append(post.count('!'))
                # 问号数量
                features.append(post.count('?'))
        
        # 归一化
        features = np.array(features, dtype=np.float32)
        if features.max() > 0:
            features = features / (features.max() + 1e-8)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _process_text(self, text, max_length):
        """Tokenize and truncate/pad text"""
        if pd.isna(text) or text == "":
            text = "[EMPTY]"
        
        # 应用数据增强
        if self.augment:
            text = self._augment_text(text)
            
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }
    
    def _calculate_time_intervals(self, timestamps):
        """Calculate time intervals between posts in days"""
        intervals = []
        for i in range(1, len(timestamps)):
            if pd.notna(timestamps[i]) and pd.notna(timestamps[i-1]):
                delta = (timestamps[i] - timestamps[i-1]).total_seconds() / 86400
                intervals.append(min(delta, 365))
            else:
                intervals.append(0)
        
        while len(intervals) < self.config.max_posts - 1:
            intervals.append(0)
        intervals = intervals[:self.config.max_posts - 1]
        
        return torch.tensor(intervals, dtype=torch.float32)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        posts = row['post_sequence'] if isinstance(row['post_sequence'], list) else []
        timestamps = row['created_utc'] if isinstance(row['created_utc'], list) else []
        
        while len(posts) < self.config.max_posts:
            posts.append("")
        posts = posts[:self.config.max_posts]
        
        post_encodings = []
        for post in posts:
            post_encodings.append(self._process_text(post, self.config.max_seq_length))
        
        input_ids = torch.stack([enc['input_ids'] for enc in post_encodings])
        attention_mask = torch.stack([enc['attention_mask'] for enc in post_encodings])
        
        time_intervals = self._calculate_time_intervals(timestamps)
        
        # 提取统计特征
        statistical_features = self._extract_statistical_features(posts) if self.config.use_statistical_features else None
        
        label = torch.tensor(row['suicide_risk'], dtype=torch.long)
        
        result = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'time_intervals': time_intervals,
            'label': label
        }
        
        if statistical_features is not None:
            result['statistical_features'] = statistical_features
            
        return result

# ========================= Model Components =========================
class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification"""
    
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CORALLayer(nn.Module):
    """CORAL layer with improved initialization"""
    
    def __init__(self, input_dim, num_classes):
        super(CORALLayer, self).__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(input_dim, num_classes - 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))
        
        # 改进的初始化
        nn.init.xavier_uniform_(self.fc.weight)
        
    def forward(self, x):
        logits = self.fc(x) + self.bias
        return logits

class AttentionPooling(nn.Module):
    """Multi-head attention pooling"""
    
    def __init__(self, hidden_size, num_heads=4):
        super(AttentionPooling, self).__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
        
    def forward(self, hidden_states, attention_mask=None):
        batch_size = hidden_states.size(0)
        query = self.query.expand(batch_size, -1, -1)
        
        if attention_mask is not None:
            attention_mask = ~attention_mask.bool()
        
        attn_output, _ = self.attention(query, hidden_states, hidden_states, key_padding_mask=attention_mask)
        
        return attn_output.squeeze(1)

class HierarchicalSuicideRiskModel(nn.Module):
    """改进的层次化模型"""
    
    def __init__(self, config):
        super(HierarchicalSuicideRiskModel, self).__init__()
        self.config = config
        
        # Load model
        try:
            self.roberta = AutoModel.from_pretrained(
                config.model_local_dir,
                trust_remote_code=False
            )
        except Exception as e:
            print(f"Loading from local dir failed ({e}), using roberta-base")
            self.roberta = RobertaModel.from_pretrained('roberta-base')
        
        # Freeze lower layers of RoBERTa for efficiency
        for param in self.roberta.embeddings.parameters():
            param.requires_grad = False
        for layer in self.roberta.encoder.layer[:6]:  # Freeze first 6 layers
            for param in layer.parameters():
                param.requires_grad = False
        
        # Time interval embedding with layer norm
        self.time_embedding = nn.Sequential(
            nn.Linear(1, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Statistical features processing
        if config.use_statistical_features:
            self.stat_feature_processor = nn.Sequential(
                nn.Linear(config.max_posts * 4, config.statistical_features_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(config.statistical_features_dim, config.statistical_features_dim),
                nn.LayerNorm(config.statistical_features_dim)
            )
        
        # Improved transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.transformer_heads,
            dim_feedforward=config.hidden_size * 4,
            dropout=config.dropout_rate,
            activation='gelu',  # 使用GELU激活
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.transformer_layers
        )
        
        # Attention pooling
        self.attention_pool = AttentionPooling(config.hidden_size, num_heads=4)
        
        # Dropout layers with different rates
        self.dropout1 = nn.Dropout(config.dropout_rate)
        self.dropout2 = nn.Dropout(config.dropout_rate * 0.8)
        
        # Final fusion layer
        fusion_dim = config.hidden_size
        if config.use_statistical_features:
            fusion_dim += config.statistical_features_dim
            
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate * 0.5)
        )
        
        # CORAL output layer
        self.coral_layer = CORALLayer(config.hidden_size, config.num_classes)
        
        # Additional classification head for ensemble
        self.classification_head = nn.Linear(config.hidden_size, config.num_classes)
        
    def encode_post(self, input_ids, attention_mask):
        """Encode a single post using RoBERTa"""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.last_hidden_state[:, 0, :]
    
    def forward(self, input_ids, attention_mask, time_intervals, statistical_features=None):
        batch_size, num_posts, seq_len = input_ids.shape
        
        # Encode each post
        post_embeddings = []
        for i in range(num_posts):
            post_repr = self.encode_post(
                input_ids[:, i, :],
                attention_mask[:, i, :]
            )
            post_embeddings.append(post_repr)
        post_embeddings = torch.stack(post_embeddings, dim=1)
        
        # Add time embeddings
        if time_intervals is not None:
            expected_len = num_posts - 1
            cur_len = time_intervals.size(1)
            if cur_len < expected_len:
                pad = torch.zeros(time_intervals.size(0), expected_len - cur_len,
                                device=time_intervals.device, dtype=time_intervals.dtype)
                time_intervals_padded = torch.cat([time_intervals, pad], dim=1)
            else:
                time_intervals_padded = time_intervals[:, :expected_len]
            
            time_embeds = self.time_embedding(time_intervals_padded.unsqueeze(-1))
            post_embeddings[:, 1:expected_len+1, :] = post_embeddings[:, 1:expected_len+1, :] + time_embeds
        
        # Apply transformer encoder
        sequence_output = self.transformer_encoder(post_embeddings)
        
        # Apply attention pooling
        user_representation = self.attention_pool(sequence_output)
        user_representation = self.dropout1(user_representation)
        
        # Fusion with statistical features
        if self.config.use_statistical_features and statistical_features is not None:
            stat_features = self.stat_feature_processor(statistical_features)
            user_representation = torch.cat([user_representation, stat_features], dim=-1)
            user_representation = self.fusion_layer(user_representation)
            user_representation = self.dropout2(user_representation)
        
        # Dual outputs
        coral_logits = self.coral_layer(user_representation)
        class_logits = self.classification_head(user_representation)
        
        return coral_logits, class_logits

# ========================= Loss Functions =========================
class CombinedLoss(nn.Module):
    """Combined loss: CORAL + Cross Entropy + Focal"""
    
    def __init__(self, num_classes, class_weights=None, label_smoothing=0.0):
        super(CombinedLoss, self).__init__()
        self.num_classes = num_classes
        self.coral_weight = 0.5
        self.ce_weight = 0.3
        self.focal_weight = 0.2
        
        # CORAL Loss
        self.coral_loss = CORALLoss(num_classes)
        
        # Cross Entropy with label smoothing
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing
        )
        
        # Focal Loss
        self.focal_loss = FocalLoss(alpha=class_weights, gamma=2)
        
    def forward(self, coral_logits, class_logits, labels):
        # CORAL loss
        coral_l = self.coral_loss(coral_logits, labels)
        
        # Cross entropy loss
        ce_l = self.ce_loss(class_logits, labels)
        
        # Focal loss
        focal_l = self.focal_loss(class_logits, labels)
        
        # Combined loss
        total_loss = (self.coral_weight * coral_l + 
                     self.ce_weight * ce_l + 
                     self.focal_weight * focal_l)
        
        return total_loss, {'coral': coral_l, 'ce': ce_l, 'focal': focal_l}

class CORALLoss(nn.Module):
    """CORAL loss for ordinal regression"""
    
    def __init__(self, num_classes):
        super(CORALLoss, self).__init__()
        self.num_classes = num_classes
        
    def forward(self, logits, labels):
        batch_size = labels.shape[0]
        levels = logits.shape[1]
        
        cumulative_labels = torch.zeros(batch_size, levels).to(labels.device)
        for i in range(levels):
            cumulative_labels[:, i] = (labels > i).float()
        
        loss = F.binary_cross_entropy_with_logits(logits, cumulative_labels, reduction='mean')
        
        return loss

def coral_predict(logits):
    """Convert CORAL logits to class predictions"""
    probas = torch.sigmoid(logits)
    predict_levels = probas > 0.5
    predicted_labels = torch.sum(predict_levels, dim=1)
    return predicted_labels

# ========================= Training Functions =========================
def train_epoch(model, dataloader, optimizer, scheduler, loss_fn, config, scaler=None):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    loss_components = defaultdict(float)
    
    progress_bar = tqdm(dataloader, desc='Training')
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        time_intervals = batch['time_intervals'].to(device)
        labels = batch['label'].to(device)
        statistical_features = batch.get('statistical_features', None)
        if statistical_features is not None:
            statistical_features = statistical_features.to(device)
        
        # Mixed precision training
        if config.use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
                loss, components = loss_fn(coral_logits, class_logits, labels)
        else:
            coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
            loss, components = loss_fn(coral_logits, class_logits, labels)
        
        loss = loss / config.gradient_accumulation_steps
        
        # Backward pass
        if config.use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
            if config.use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
        
        # Track metrics
        total_loss += loss.item() * config.gradient_accumulation_steps
        for k, v in components.items():
            loss_components[k] += v.item()
        
        # Use ensemble prediction
        coral_preds = coral_predict(coral_logits)
        class_preds = torch.argmax(class_logits, dim=1)
        # Average predictions
        preds = (coral_preds + class_preds) / 2
        preds = torch.round(preds).long()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item() * config.gradient_accumulation_steps})
    
    avg_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, macro_f1, loss_components

def evaluate(model, dataloader, loss_fn, config):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_coral_preds = []
    all_class_preds = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            time_intervals = batch['time_intervals'].to(device)
            labels = batch['label'].to(device)
            statistical_features = batch.get('statistical_features', None)
            if statistical_features is not None:
                statistical_features = statistical_features.to(device)
            
            coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
            loss, _ = loss_fn(coral_logits, class_logits, labels)
            
            total_loss += loss.item()
            
            # Ensemble prediction
            coral_preds = coral_predict(coral_logits)
            class_preds = torch.argmax(class_logits, dim=1)
            preds = (coral_preds + class_preds) / 2
            preds = torch.round(preds).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_coral_preds.extend(coral_preds.cpu().numpy())
            all_class_preds.extend(class_preds.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    mae = np.mean(np.abs(np.array(all_preds) - np.array(all_labels)))
    kappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
    
    # Per-class F1 scores
    class_f1_scores = f1_score(all_labels, all_preds, average=None)
    
    print("\nClassification Report (Ensemble):")
    print(classification_report(all_labels, all_preds, 
                              target_names=config.label_names,
                              digits=4))
    
    return avg_loss, macro_f1, mae, kappa, all_preds, all_labels, class_f1_scores

# ========================= K-Fold Cross Validation =========================
def train_kfold(config):
    """5折交叉验证训练"""
    
    # Load data
    print("Loading data...")
    if str(config.train_data_path).lower().endswith('.csv'):
        data = pd.read_csv(config.train_data_path, dtype=str)
        
        def _parse_list_cell(x):
            if pd.isna(x):
                return []
            if isinstance(x, list):
                return x
            if isinstance(x, str):
                try:
                    val = ast.literal_eval(x)
                    if isinstance(val, list):
                        return val
                except Exception:
                    pass
                for sep in ['|||', '||', '\n', ';', '\t']:
                    if sep in x:
                        parts = [s.strip() for s in x.split(sep) if s.strip()]
                        return parts
                return [x]
            return [x]

        data['post_sequence'] = data.get('post_sequence', '').apply(_parse_list_cell)
        
        def _parse_times(x):
            if pd.isna(x):
                return []
            if isinstance(x, list):
                return [pd.to_datetime(t, errors='coerce') for t in x]
            if isinstance(x, str):
                try:
                    val = ast.literal_eval(x)
                    if isinstance(val, list):
                        return [pd.to_datetime(t, errors='coerce') for t in val]
                except Exception:
                    pass
                for sep in ['|||', '||', '\n', ';', '\t']:
                    if sep in x:
                        parts = [s.strip() for s in x.split(sep) if s.strip()]
                        return [pd.to_datetime(t, errors='coerce') for t in parts]
                return [pd.to_datetime(x, errors='coerce')]
            return [pd.to_datetime(x, errors='coerce')]

        data['created_utc'] = data.get('created_utc', '').apply(_parse_times)
        
        if 'suicide_risk' in data.columns:
            data['suicide_risk'] = data['suicide_risk'].astype(int)
    else:
        with open(config.train_data_path, 'rb') as f:
            data = pickle.load(f)
    
    print(f"Total samples: {len(data)}")
    print(f"Label distribution: \n{data['suicide_risk'].value_counts().sort_index()}")
    
    # Initialize tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    tokenizer.add_tokens(['[EMPTY]'])
    
    # K-Fold setup
    kfold = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=42)
    
    # Results storage
    fold_results = []
    all_oof_predictions = np.zeros(len(data))
    all_oof_labels = data['suicide_risk'].values
    
    # Calculate class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(data['suicide_risk']),
        y=data['suicide_risk']
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    # Training each fold
    for fold, (train_idx, val_idx) in enumerate(kfold.split(data, data['suicide_risk'])):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{config.n_folds}")
        print(f"{'='*60}")
        
        # Split data
        train_data = data.iloc[train_idx].reset_index(drop=True)
        val_data = data.iloc[val_idx].reset_index(drop=True)
        
        print(f"Train samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        # Create datasets
        train_dataset = SuicideRiskDataset(train_data, tokenizer, config, augment=True)
        val_dataset = SuicideRiskDataset(val_data, tokenizer, config, augment=False)
        
        # Create data loaders with weighted sampling for training
        labels = train_data['suicide_risk'].values
        class_counts = np.bincount(labels.astype(int))
        weights = 1.0 / (class_counts + 1e-8)
        sample_weights = weights[labels.astype(int)]
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Initialize model
        model = HierarchicalSuicideRiskModel(config).to(device)
        model.roberta.resize_token_embeddings(len(tokenizer))
        
        # Initialize loss function
        loss_fn = CombinedLoss(config.num_classes, class_weights, config.label_smoothing)
        
        # Setup optimizer
        roberta_params = list(model.roberta.parameters())
        other_params = [p for n, p in model.named_parameters() if 'roberta' not in n]
        
        optimizer = AdamW([
            {'params': roberta_params, 'lr': config.learning_rate_roberta},
            {'params': other_params, 'lr': config.learning_rate_transformer}
        ], weight_decay=config.weight_decay)
        
        # Setup scheduler
        total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
        warmup_steps = int(total_steps * config.warmup_ratio)
        
        if config.scheduler_type == 'cosine':
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        else:
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if config.use_amp and torch.cuda.is_available() else None
        
        # Training loop for this fold
        best_val_f1 = 0
        best_val_kappa = 0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(config.num_epochs):
            print(f"\nEpoch {epoch+1}/{config.num_epochs}")
            
            # Train
            train_loss, train_f1, train_components = train_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, config, scaler
            )
            print(f"Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}")
            print(f"Loss Components - CORAL: {train_components['coral']/len(train_loader):.4f}, "
                  f"CE: {train_components['ce']/len(train_loader):.4f}, "
                  f"Focal: {train_components['focal']/len(train_loader):.4f}")
            
            # Validate
            val_loss, val_f1, val_mae, val_kappa, val_preds, val_labels, class_f1 = evaluate(
                model, val_loader, loss_fn, config
            )
            print(f"Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}, "
                  f"Val MAE: {val_mae:.4f}, Val Kappa: {val_kappa:.4f}")
            print(f"Per-class F1: {dict(zip(config.label_names, class_f1))}")
            
            # Check for improvement
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_kappa = val_kappa
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"✓ New best model! F1: {best_val_f1:.4f}, Kappa: {best_val_kappa:.4f}")
                
                # Save fold model
                torch.save({
                    'fold': fold,
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_f1': best_val_f1,
                    'val_kappa': best_val_kappa,
                    'config': config
                }, str(OUTPUTS_DIR / f'fold_{fold+1}_best_model.pt'))
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    print("Early stopping triggered!")
                    break
        
        # Load best model for fold predictions
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            
        # Get final validation predictions for this fold
        _, val_f1, val_mae, val_kappa, val_preds, _, class_f1 = evaluate(
            model, val_loader, loss_fn, config
        )
        
        # Store OOF predictions
        all_oof_predictions[val_idx] = val_preds
        
        # Store fold results
        fold_results.append({
            'fold': fold + 1,
            'val_f1': val_f1,
            'val_mae': val_mae,
            'val_kappa': val_kappa,
            'per_class_f1': class_f1
        })
        
        print(f"\nFold {fold+1} Final Results:")
        print(f"Macro F1: {val_f1:.4f}")
        print(f"MAE: {val_mae:.4f}")
        print(f"Quadratic Kappa: {val_kappa:.4f}")
    
    # Overall results
    print("\n" + "="*60)
    print("CROSS-VALIDATION RESULTS")
    print("="*60)
    
    # Calculate overall metrics
    overall_f1 = f1_score(all_oof_labels, all_oof_predictions, average='macro')
    overall_mae = np.mean(np.abs(all_oof_predictions - all_oof_labels))
    overall_kappa = cohen_kappa_score(all_oof_labels, all_oof_predictions, weights='quadratic')
    
    print(f"\nOverall OOF Macro F1: {overall_f1:.4f}")
    print(f"Overall OOF MAE: {overall_mae:.4f}")
    print(f"Overall OOF Kappa: {overall_kappa:.4f}")
    
    # Per-fold summary
    print("\nPer-Fold Results:")
    for result in fold_results:
        print(f"Fold {result['fold']}: F1={result['val_f1']:.4f}, "
              f"MAE={result['val_mae']:.4f}, Kappa={result['val_kappa']:.4f}")
    
    # Average and std
    avg_f1 = np.mean([r['val_f1'] for r in fold_results])
    std_f1 = np.std([r['val_f1'] for r in fold_results])
    avg_mae = np.mean([r['val_mae'] for r in fold_results])
    std_mae = np.std([r['val_mae'] for r in fold_results])
    avg_kappa = np.mean([r['val_kappa'] for r in fold_results])
    std_kappa = np.std([r['val_kappa'] for r in fold_results])
    
    print(f"\nAverage F1: {avg_f1:.4f} ± {std_f1:.4f}")
    print(f"Average MAE: {avg_mae:.4f} ± {std_mae:.4f}")
    print(f"Average Kappa: {avg_kappa:.4f} ± {std_kappa:.4f}")
    
    # Confusion Matrix
    print("\nOverall Confusion Matrix:")
    cm = confusion_matrix(all_oof_labels, all_oof_predictions)
    print(cm)
    
    # Save results
    results = {
        'fold_results': fold_results,
        'overall_f1': overall_f1,
        'overall_mae': overall_mae,
        'overall_kappa': overall_kappa,
        'oof_predictions': all_oof_predictions.tolist(),
        'true_labels': all_oof_labels.tolist(),
        'confusion_matrix': cm.tolist()
    }
    
    with open(OUTPUTS_DIR / 'kfold_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.label_names,
                yticklabels=config.label_names)
    plt.title('Overall Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / 'confusion_matrix.png')
    plt.show()
    
    return fold_results, overall_f1, overall_mae, overall_kappa

# ========================= Ensemble Prediction =========================
def ensemble_predict(models, tokenizer, post_sequence, timestamps, config):
    """使用多个模型进行集成预测"""
    all_predictions = []
    all_coral_logits = []
    all_class_logits = []
    
    # Create temporary dataset
    temp_data = pd.DataFrame([{
        'post_sequence': post_sequence,
        'created_utc': timestamps,
        'suicide_risk': 0  # Dummy label
    }])
    
    dataset = SuicideRiskDataset(temp_data, tokenizer, config, augment=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    for model in models:
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                time_intervals = batch['time_intervals'].to(device)
                statistical_features = batch.get('statistical_features', None)
                if statistical_features is not None:
                    statistical_features = statistical_features.to(device)
                
                coral_logits, class_logits = model(
                    input_ids, attention_mask, time_intervals, statistical_features
                )
                
                coral_pred = coral_predict(coral_logits)
                class_pred = torch.argmax(class_logits, dim=1)
                
                all_coral_logits.append(coral_logits.cpu())
                all_class_logits.append(class_logits.cpu())
                all_predictions.append((coral_pred.cpu() + class_pred.cpu()) / 2)
    
    # Average predictions
    avg_prediction = torch.stack(all_predictions).mean(dim=0)
    final_prediction = torch.round(avg_prediction).long()
    
    # Get confidence scores
    avg_coral_logits = torch.stack(all_coral_logits).mean(dim=0)
    avg_class_logits = torch.stack(all_class_logits).mean(dim=0)
    
    coral_probs = torch.sigmoid(avg_coral_logits)
    class_probs = F.softmax(avg_class_logits, dim=-1)
    
    return {
        'predicted_class': int(final_prediction[0]),
        'predicted_label': config.label_names[int(final_prediction[0])],
        'coral_probabilities': coral_probs[0].numpy(),
        'class_probabilities': class_probs[0].numpy(),
        'confidence': float(class_probs[0].max())
    }

# ========================= Load Ensemble Models =========================
def load_ensemble_models(config, tokenizer, n_folds=5):
    """加载所有折的最佳模型"""
    models = []
    for fold in range(n_folds):
        model_path = str(OUTPUTS_DIR / f'fold_{fold+1}_best_model.pt')
        if os.path.exists(model_path):
            model = HierarchicalSuicideRiskModel(config).to(device)
            model.roberta.resize_token_embeddings(len(tokenizer))
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            models.append(model)
            print(f"Loaded model from fold {fold+1}")
        else:
            print(f"Warning: Model for fold {fold+1} not found")
    return models

# ========================= Main Execution =========================
if __name__ == "__main__":
    config = Config()
    
    # Train with K-Fold
    fold_results, overall_f1, overall_mae, overall_kappa = train_kfold(config)
    
    # Load ensemble models for inference
    print("\n" + "="*60)
    print("ENSEMBLE INFERENCE EXAMPLE")
    print("="*60)
    
    # Initialize tokenizer for inference
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenizer.add_tokens(['[EMPTY]'])
    
    # Load all fold models
    ensemble_models = load_ensemble_models(config, tokenizer, config.n_folds)
    
    if ensemble_models:
        # Example inference
        example_posts = [
            "I'm feeling really down lately",
            "Things are getting worse",
            "I don't know what to do anymore",
            "I can't take this pain",
            "Maybe it's time to end it all"
        ]
        
        from datetime import datetime, timedelta
        base_time = datetime.now()
        example_timestamps = [
            base_time - timedelta(days=14),
            base_time - timedelta(days=10),
            base_time - timedelta(days=6),
            base_time - timedelta(days=2),
            base_time
        ]
        
        # Make ensemble prediction
        result = ensemble_predict(ensemble_models, tokenizer, example_posts, example_timestamps, config)
        
        print(f"\nPredicted Risk Level: {result['predicted_label']} (Class {result['predicted_class']})")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Class Probabilities: {result['class_probabilities']}")
        print(f"CORAL Probabilities: {result['coral_probabilities']}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)