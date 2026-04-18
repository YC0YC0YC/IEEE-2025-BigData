# run_no_transformer.py
#
# This script runs ONLY the ablated model without the Transformer encoder.

import os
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
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import warnings
from transformers import AutoTokenizer, AutoModel
import ast
import random
import json
from pathlib import Path

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'

# Set seeds
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========================= Ablation Configuration =========================
class AblationConfig:
    """Configuration for ablation experiments"""
    train_data_path = str(DATA_DIR / 'train_xiu.csv')
    model_local_dir = str(MODELS_DIR / 'mental')
    max_seq_length = 512
    max_posts = 5
    hidden_size = 768
    transformer_heads = 8
    transformer_layers = 3
    dropout_rate = 0.3
    batch_size = 8
    learning_rate_roberta = 2e-5
    learning_rate_transformer = 1e-4
    num_epochs = 15
    warmup_ratio = 0.1
    weight_decay = 0.01
    gradient_accumulation_steps = 2
    max_grad_norm = 1.0
    validation_split_ratio = 0.2
    num_classes = 4
    patience = 3
    ablation_mode = 'no_transformer'  # This is the key change for this file

# ========================= Simplified Dataset =========================
# (Dataset class is identical to the baseline script, so it's copied here)
class AblationDataset(Dataset):
    def __init__(self, data, tokenizer, config):
        self.data = data
        self.tokenizer = tokenizer
        self.config = config

    def __len__(self):
        return len(self.data)

    def _process_text(self, text, max_length):
        if pd.isna(text) or text == "": text = "[EMPTY]"
        encoding = self.tokenizer(text, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
        return {'input_ids': encoding['input_ids'].squeeze(), 'attention_mask': encoding['attention_mask'].squeeze()}

    def _calculate_time_intervals(self, timestamps):
        intervals = []
        for i in range(1, len(timestamps)):
            if pd.notna(timestamps[i]) and pd.notna(timestamps[i-1]):
                intervals.append(min((timestamps[i] - timestamps[i-1]).total_seconds() / 86400, 365))
            else: intervals.append(0)
        while len(intervals) < self.config.max_posts - 1: intervals.append(0)
        return torch.tensor(intervals[:self.config.max_posts - 1], dtype=torch.float32)

    def _extract_statistical_features(self, posts):
        features = []
        for post in posts:
            if pd.isna(post) or post == "" or post == "[EMPTY]": features.extend([0, 0, 0, 0])
            else: features.extend([len(post), len(post.split()), post.count('!'), post.count('?')])
        features = np.array(features, dtype=np.float32)
        if features.max() > 0: features = features / (features.max() + 1e-8)
        return torch.tensor(features, dtype=torch.float32)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        posts = row['post_sequence'] if isinstance(row['post_sequence'], list) else []
        timestamps = row['created_utc'] if isinstance(row['created_utc'], list) else []
        while len(posts) < self.config.max_posts: posts.append("")
        posts = posts[:self.config.max_posts]
        post_encodings = [self._process_text(post, self.config.max_seq_length) for post in posts]
        return {
            'input_ids': torch.stack([enc['input_ids'] for enc in post_encodings]),
            'attention_mask': torch.stack([enc['attention_mask'] for enc in post_encodings]),
            'time_intervals': self._calculate_time_intervals(timestamps),
            'statistical_features': self._extract_statistical_features(posts),
            'label': torch.tensor(row['suicide_risk'], dtype=torch.long)
        }

# ========================= Model and Loss Components =========================
class CORALLayer(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes - 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))
        nn.init.xavier_uniform_(self.fc.weight)
    def forward(self, x): return self.fc(x) + self.bias

class CORALLoss(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
    def forward(self, logits, labels):
        levels = torch.zeros(labels.shape[0], logits.shape[1]).to(labels.device)
        for i in range(logits.shape[1]): levels[:, i] = (labels > i).float()
        return F.binary_cross_entropy_with_logits(logits, levels, reduction='mean')

def coral_predict(logits):
    return torch.sum(torch.sigmoid(logits) > 0.5, dim=1)

class AblatedModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        try: self.roberta = AutoModel.from_pretrained(config.model_local_dir)
        except: self.roberta = RobertaModel.from_pretrained('roberta-base')
        for param in self.roberta.embeddings.parameters(): param.requires_grad = False
        for layer in self.roberta.encoder.layer[:6]:
            for param in layer.parameters(): param.requires_grad = False

        # Transformer is removed for this model
        self.transformer_encoder = None
        
        # Other components remain
        self.time_embedding = nn.Sequential(nn.Linear(1, config.hidden_size), nn.LayerNorm(config.hidden_size), nn.ReLU(), nn.Dropout(0.1))
        self.stat_feature_processor = nn.Sequential(nn.Linear(config.max_posts * 4, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.LayerNorm(64))
        self.fusion_layer = nn.Sequential(nn.Linear(config.hidden_size + 64, config.hidden_size), nn.LayerNorm(config.hidden_size), nn.ReLU(), nn.Dropout(config.dropout_rate * 0.5))
        self.dropout = nn.Dropout(config.dropout_rate)
        self.coral_layer = CORALLayer(config.hidden_size, config.num_classes)
        self.classification_head = nn.Linear(config.hidden_size, config.num_classes)

    def encode_post(self, input_ids, attention_mask):
        return self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]

    def forward(self, input_ids, attention_mask, time_intervals, statistical_features):
        num_posts = input_ids.shape[1]
        post_embeddings = torch.stack([self.encode_post(input_ids[:, i, :], attention_mask[:, i, :]) for i in range(num_posts)], dim=1)
        expected_len = num_posts - 1
        cur_len = time_intervals.size(1)
        if cur_len < expected_len: time_intervals = torch.cat([time_intervals, torch.zeros(time_intervals.size(0), expected_len - cur_len, device=time_intervals.device)], dim=1)
        time_embeds = self.time_embedding(time_intervals[:, :expected_len].unsqueeze(-1))
        post_embeddings[:, 1:expected_len+1, :] += time_embeds
        
        # KEY CHANGE: Simple averaging instead of Transformer
        user_representation = self.dropout(post_embeddings.mean(dim=1))
        
        stat_features = self.stat_feature_processor(statistical_features)
        user_representation = self.fusion_layer(torch.cat([user_representation, stat_features], dim=-1))
        user_representation = self.dropout(user_representation)
        return self.coral_layer(user_representation), self.classification_head(user_representation)

class FullModelLoss(nn.Module):
    def __init__(self, num_classes, class_weights=None):
        super().__init__()
        self.coral_loss = CORALLoss(num_classes)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    def forward(self, coral_logits, class_logits, labels):
        return 0.5 * self.coral_loss(coral_logits, labels) + 0.5 * self.ce_loss(class_logits, labels)

# ========================= Training & Evaluation Functions =========================
# (These functions are identical to the baseline script and are copied here)
def train_epoch(model, dataloader, optimizer, scheduler, loss_fn, config):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for batch_idx, batch in enumerate(tqdm(dataloader, desc='Training', leave=False)):
        labels = batch['label'].to(device)
        coral_logits, class_logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['time_intervals'].to(device), batch['statistical_features'].to(device))
        loss = loss_fn(coral_logits, class_logits, labels) / config.gradient_accumulation_steps
        loss.backward()
        if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
        total_loss += loss.item() * config.gradient_accumulation_steps
        preds = torch.round((coral_predict(coral_logits) + torch.argmax(class_logits, dim=1)) / 2).long()
        all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    return total_loss / len(dataloader), f1_score(all_labels, all_preds, average='macro')

def evaluate(model, dataloader, loss_fn, config):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating', leave=False):
            labels = batch['label'].to(device)
            coral_logits, class_logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['time_intervals'].to(device), batch['statistical_features'].to(device))
            total_loss += loss_fn(coral_logits, class_logits, labels).item()
            preds = torch.round((coral_predict(coral_logits) + torch.argmax(class_logits, dim=1)) / 2).long()
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    return (total_loss / len(dataloader), f1_score(all_labels, all_preds, average='macro'),
            np.mean(np.abs(np.array(all_preds) - np.array(all_labels))),
            cohen_kappa_score(all_labels, all_preds, weights='quadratic'))

# ========================= Experiment Runner =========================
def run_no_transformer_only():
    print("\n" + "="*60 + "\nRUNNING ABLATION: NO TRANSFORMER\n" + "="*60)
    config = AblationConfig()
    
    # Load and split data
    data = pd.read_csv(config.train_data_path, dtype=str)
    def _parse_list(x):
        try: return ast.literal_eval(x) if isinstance(x, str) else []
        except: return [s.strip() for s in x.split('|||') if s.strip()]
    data['post_sequence'] = data.get('post_sequence', '').apply(_parse_list)
    data['created_utc'] = data.get('created_utc', '').apply(lambda x: [pd.to_datetime(t, errors='coerce') for t in _parse_list(x)])
    data['suicide_risk'] = data['suicide_risk'].astype(int)
    train_data, val_data = train_test_split(data, test_size=config.validation_split_ratio, random_state=42, stratify=data['suicide_risk'])
    
    # Setup Dataloaders, Model, etc.
    try: tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except: tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenizer.add_tokens(['[EMPTY]'])
    
    class_weights = torch.tensor(compute_class_weight('balanced', classes=np.unique(train_data['suicide_risk']), y=train_data['suicide_risk']), dtype=torch.float32).to(device)
    train_dataset = AblationDataset(train_data.reset_index(drop=True), tokenizer, config)
    val_dataset = AblationDataset(val_data.reset_index(drop=True), tokenizer, config)
    labels = train_data['suicide_risk'].values.astype(int)
    sample_weights = (1.0 / (np.bincount(labels) + 1e-8))[labels]
    sampler = WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double), len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    model = AblatedModel(config).to(device)
    model.roberta.resize_token_embeddings(len(tokenizer))
    loss_fn = FullModelLoss(config.num_classes, class_weights)
    
    optimizer = AdamW([{'params': model.roberta.parameters(), 'lr': config.learning_rate_roberta},
                       {'params': [p for n, p in model.named_parameters() if 'roberta' not in n], 'lr': config.learning_rate_transformer}],
                      weight_decay=config.weight_decay)
    total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * config.warmup_ratio), num_training_steps=total_steps)
    
    # Training Loop
    best_val_f1, final_result, patience_counter = 0, {}, 0
    print(f"Starting training for {config.num_epochs} epochs...")
    for epoch in range(config.num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{config.num_epochs} ---")
        train_loss, train_f1 = train_epoch(model, train_loader, optimizer, scheduler, loss_fn, config)
        val_loss, val_f1, val_mae, val_kappa = evaluate(model, val_loader, loss_fn, config)
        print(f"Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}\nVal Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}, Val MAE: {val_mae:.4f}, Val Kappa: {val_kappa:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1, final_result, patience_counter = val_f1, {'val_f1': val_f1, 'val_mae': val_mae, 'val_kappa': val_kappa}, 0
            print(f"New best F1 score: {best_val_f1:.4f}.")
        else:
            patience_counter += 1
            if patience_counter >= config.patience: print("Early stopping triggered."); break
    
    if not final_result: final_result = {'val_f1': val_f1, 'val_mae': val_mae, 'val_kappa': val_kappa}
    final_result['ablation_mode'] = 'no_transformer'
    
    # Reporting
    print("\n" + "="*60 + "\nNO TRANSFORMER MODEL RESULTS\n" + "="*60)
    print(f"{'Metric':<25} {'Score'}\n" + "-" * 35)
    print(f"{'Macro F1':<25} {final_result.get('val_f1', 0.0):.4f}")
    print(f"{'MAE':<25} {final_result.get('val_mae', 0.0):.4f}")
    print(f"{'Quadratic Kappa':<25} {final_result.get('val_kappa', 0.0):.4f}")
    
    with open('ablation_result_no_transformer.json', 'w') as f:
        json.dump(final_result, f, indent=2)
    print("\n" + "="*60 + f"\nNO TRANSFORMER RUN COMPLETED\nResults saved to ablation_result_no_transformer.json\n" + "="*60)

if __name__ == "__main__":
    if not os.path.exists(AblationConfig.train_data_path):
        print(f"Creating dummy {AblationConfig.train_data_path} for demonstration...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            'post_sequence': ["Down.|||Nothing is right.", "Thinking about ending it.|||No hope.", "Tried to overdose.", "Feeling better.", "Test post."] * 40,
            'created_utc': ["['2023-01-01', '2023-01-02']"] * 200,
            'suicide_risk': [1, 2, 3, 0, 0] * 40
        }).to_csv(AblationConfig.train_data_path, index=False)
    run_no_transformer_only()