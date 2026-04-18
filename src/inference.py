import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, RobertaTokenizer, RobertaModel
from tqdm import tqdm
import random
import ast
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
OUTPUTS_DIR = ROOT / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# ========================= 核心代码：从训练脚本中复制 =========================
# (这部分代码与之前相同，保持不变)

# Set seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Configuration Class
class Config:
    train_data_path = str(DATA_DIR / 'train_xiu.csv')
    model_local_dir = str(MODELS_DIR / 'mental')
    max_seq_length = 512
    max_posts = 5
    hidden_size = 768
    transformer_heads = 8
    transformer_layers = 3
    dropout_rate = 0.3
    use_statistical_features = True
    statistical_features_dim = 64
    batch_size = 8
    num_epochs = 20
    n_folds = 5
    num_classes = 4
    label_names = ['no_risk', 'ideation', 'behavior', 'attempt']

# Dataset Class (保持不变)
class SuicideRiskDataset(Dataset):
    def __init__(self, data, tokenizer, config):
        self.data = data
        self.tokenizer = tokenizer
        self.config = config
    def __len__(self):
        return len(self.data)
    def _extract_statistical_features(self, posts):
        features = []
        for post in posts:
            if pd.isna(post) or post == "" or post == "[EMPTY]": features.extend([0, 0, 0, 0])
            else:
                features.extend([len(post), len(post.split()), post.count('!'), post.count('?')])
        features = np.array(features, dtype=np.float32)
        if features.max() > 0: features = features / (features.max() + 1e-8)
        return torch.tensor(features, dtype=torch.float32)
    def _process_text(self, text, max_length):
        if pd.isna(text) or text == "": text = "[EMPTY]"
        encoding = self.tokenizer(text, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
        return {'input_ids': encoding['input_ids'].squeeze(), 'attention_mask': encoding['attention_mask'].squeeze()}
    def _calculate_time_intervals(self, timestamps):
        intervals = []
        for i in range(1, len(timestamps)):
            if pd.notna(timestamps[i]) and pd.notna(timestamps[i-1]):
                delta = (timestamps[i] - timestamps[i-1]).total_seconds() / 86400
                intervals.append(min(delta, 365))
            else: intervals.append(0)
        while len(intervals) < self.config.max_posts - 1: intervals.append(0)
        intervals = intervals[:self.config.max_posts - 1]
        return torch.tensor(intervals, dtype=torch.float32)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        posts = row['post_sequence'] if isinstance(row['post_sequence'], list) else []
        timestamps = row['created_utc'] if isinstance(row['created_utc'], list) else []
        while len(posts) < self.config.max_posts: posts.append("")
        posts = posts[:self.config.max_posts]
        post_encodings = [self._process_text(post, self.config.max_seq_length) for post in posts]
        input_ids = torch.stack([enc['input_ids'] for enc in post_encodings])
        attention_mask = torch.stack([enc['attention_mask'] for enc in post_encodings])
        time_intervals = self._calculate_time_intervals(timestamps)
        result = {'input_ids': input_ids, 'attention_mask': attention_mask, 'time_intervals': time_intervals}
        if self.config.use_statistical_features:
            result['statistical_features'] = self._extract_statistical_features(posts)
        return result

# Model Components and Model Class (保持不变)
class CORALLayer(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(CORALLayer, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes - 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))
        nn.init.xavier_uniform_(self.fc.weight)
    def forward(self, x): return self.fc(x) + self.bias
class AttentionPooling(nn.Module):
    def __init__(self, hidden_size, num_heads=4):
        super(AttentionPooling, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
    def forward(self, hidden_states, attention_mask=None):
        query = self.query.expand(hidden_states.size(0), -1, -1)
        if attention_mask is not None: attention_mask = ~attention_mask.bool()
        attn_output, _ = self.attention(query, hidden_states, hidden_states, key_padding_mask=attention_mask)
        return attn_output.squeeze(1)
class HierarchicalSuicideRiskModel(nn.Module):
    def __init__(self, config):
        super(HierarchicalSuicideRiskModel, self).__init__()
        self.config = config
        try: self.roberta = AutoModel.from_pretrained(config.model_local_dir, trust_remote_code=False)
        except Exception: self.roberta = RobertaModel.from_pretrained('roberta-base')
        self.time_embedding = nn.Sequential(nn.Linear(1, config.hidden_size), nn.LayerNorm(config.hidden_size), nn.ReLU(), nn.Dropout(0.1))
        if config.use_statistical_features:
            self.stat_feature_processor = nn.Sequential(nn.Linear(config.max_posts*4, config.statistical_features_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(config.statistical_features_dim, config.statistical_features_dim), nn.LayerNorm(config.statistical_features_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=config.hidden_size, nhead=config.transformer_heads, dim_feedforward=config.hidden_size*4, dropout=config.dropout_rate, activation='gelu', batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.transformer_layers)
        self.attention_pool = AttentionPooling(config.hidden_size, num_heads=4)
        self.dropout1 = nn.Dropout(config.dropout_rate)
        fusion_dim = config.hidden_size
        if config.use_statistical_features: fusion_dim += config.statistical_features_dim
        self.fusion_layer = nn.Sequential(nn.Linear(fusion_dim, config.hidden_size), nn.LayerNorm(config.hidden_size), nn.ReLU(), nn.Dropout(config.dropout_rate*0.5))
        self.coral_layer = CORALLayer(config.hidden_size, config.num_classes)
        self.classification_head = nn.Linear(config.hidden_size, config.num_classes)
    def encode_post(self, input_ids, attention_mask): return self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
    def forward(self, input_ids, attention_mask, time_intervals, statistical_features=None):
        num_posts = input_ids.shape[1]
        post_embeddings = torch.stack([self.encode_post(input_ids[:, i, :], attention_mask[:, i, :]) for i in range(num_posts)], dim=1)
        if time_intervals is not None:
            expected_len = num_posts - 1
            time_embeds = self.time_embedding(time_intervals[:, :expected_len].unsqueeze(-1))
            post_embeddings[:, 1:expected_len+1, :] += time_embeds
        sequence_output = self.transformer_encoder(post_embeddings)
        user_representation = self.attention_pool(sequence_output)
        user_representation = self.dropout1(user_representation)
        if self.config.use_statistical_features and statistical_features is not None:
            stat_features = self.stat_feature_processor(statistical_features)
            user_representation = torch.cat([user_representation, stat_features], dim=-1)
            user_representation = self.fusion_layer(user_representation)
        return self.coral_layer(user_representation), self.classification_head(user_representation)
def coral_predict(logits):
    return torch.sum(torch.sigmoid(logits) > 0.5, dim=1)

# ========================= 推理专用函数 =========================

def load_ensemble_models(config, tokenizer, n_folds=5):
    """加载所有折的最佳模型"""
    models = []
    for fold in range(n_folds):
        model_path = str(OUTPUTS_DIR / f'fold_{fold+1}_best_model.pt')
        if os.path.exists(model_path):
            model = HierarchicalSuicideRiskModel(config).to(device)
            model.roberta.resize_token_embeddings(len(tokenizer))
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            models.append(model)
            print(f"成功加载模型: {model_path}")
        else:
            print(f"警告: 找不到模型文件 {model_path}，已跳过。")
    return models

# ====================  关键修改在这里 (1/2)  ====================
def ensemble_predict_batch(models, batch, device, prediction_mode='ensemble'):
    """
    对一个批次的数据进行集成预测。
    prediction_mode: 'ensemble', 'coral', or 'class'
    """
    all_coral_logits, all_class_logits = [], []
    
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    time_intervals = batch['time_intervals'].to(device)
    statistical_features = batch.get('statistical_features')
    if statistical_features is not None:
        statistical_features = statistical_features.to(device)
        
    with torch.no_grad():
        for model in models:
            coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
            all_coral_logits.append(coral_logits.cpu())
            all_class_logits.append(class_logits.cpu())
    
    avg_coral_logits = torch.stack(all_coral_logits).mean(dim=0)
    avg_class_logits = torch.stack(all_class_logits).mean(dim=0)
    
    coral_preds = coral_predict(avg_coral_logits)
    class_preds = torch.argmax(avg_class_logits, dim=1)
    
    # 根据选择的模式返回不同的预测结果
    if prediction_mode == 'coral':
        final_preds = coral_preds
    elif prediction_mode == 'class':
        final_preds = class_preds
    elif prediction_mode == 'ensemble':
        avg_preds = (coral_preds.float() + class_preds.float()) / 2
        final_preds = torch.round(avg_preds).long()
    else:
        # 如果提供了无效模式，默认使用ensemble并打印警告
        print(f"警告: 无效的 prediction_mode '{prediction_mode}'。将使用 'ensemble' 模式。")
        avg_preds = (coral_preds.float() + class_preds.float()) / 2
        final_preds = torch.round(avg_preds).long()
        
    return final_preds.numpy()
# ====================================================================

# 数据解析辅助函数 (保持不变)
def _parse_list_cell(x):
    if pd.isna(x): return []
    if isinstance(x, str):
        try: return ast.literal_eval(x)
        except: pass
        for sep in ['|||', '||', '\n', ';', '\t']:
            if sep in x: return [s.strip() for s in x.split(sep) if s.strip()]
    return [x] if not isinstance(x, list) else x
def _parse_times(x):
    if pd.isna(x): return []
    if isinstance(x, str):
        try: val = ast.literal_eval(x); return [pd.to_datetime(t, errors='coerce') for t in val]
        except: pass
        for sep in ['|||', '||', '\n', ';', '\t']:
            if sep in x: return [pd.to_datetime(t, errors='coerce') for t in x.split(sep) if s.strip()]
    return [pd.to_datetime(t, errors='coerce') for t in x] if isinstance(x, list) else [pd.to_datetime(x, errors='coerce')]

# ========================= 主程序 =========================
if __name__ == "__main__":
    # ====================  关键修改在这里 (2/2)  ====================
    # 在这里选择你的预测模式:
    # 'ensemble': 默认模式，取 coral 和 class 预测的平均值
    # 'coral'   : 只使用 CORAL 头的预测结果
    # 'class'   : 只使用标准分类头的预测结果
    prediction_mode = 'coral'  # <-- 修改这里来切换模式
    # ====================================================================

    # 1. 初始化设置
    print("开始初始化...")
    config = Config()
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"预测模式已设置为: '{prediction_mode}'")


    # 2. 加载分词器 (Tokenizer)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
        print(f"从本地 '{config.model_local_dir}' 加载分词器。")
    except Exception as e:
        print(f"无法从本地加载分词器 ({e})，转为使用 'roberta-base'。")
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenizer.add_tokens(['[EMPTY]'])
    
    # 3. 加载所有训练好的模型
    print("\n加载集成模型...")
    ensemble_models = load_ensemble_models(config, tokenizer, config.n_folds)
    if not ensemble_models:
        print("错误：没有加载任何模型，请检查模型文件路径是否正确。程序将退出。")
        exit()
    print(f"成功加载 {len(ensemble_models)} 个模型用于集成预测。")

    # 4. 加载并预处理待评估数据
    print("\n加载并处理待评估文件...")
    eval_file_path = str(DATA_DIR / 'evaluate_on_leaderboard.csv')
    try:
        eval_df = pd.read_csv(eval_file_path)
    except FileNotFoundError:
        print(f"错误：找不到待评估文件 '{eval_file_path}'。请确保文件在当前目录下。")
        exit()
        
    eval_df['post_sequence_parsed'] = eval_df['post_sequence'].apply(_parse_list_cell)
    eval_df['created_utc_parsed'] = eval_df['created_utc'].apply(_parse_times)
    
    inference_data = pd.DataFrame({
        'post_sequence': eval_df['post_sequence_parsed'],
        'created_utc': eval_df['created_utc_parsed']
    })
    
    eval_dataset = SuicideRiskDataset(inference_data, tokenizer, config)
    eval_loader = DataLoader(eval_dataset, batch_size=config.batch_size, shuffle=False)
    print(f"数据加载完成，共 {len(eval_df)} 条记录。")

    # 5. 执行集成预测
    print("\n开始执行集成预测...")
    all_predictions = []
    for batch in tqdm(eval_loader, desc="正在预测"):
        # 将选择的模式传入预测函数
        preds = ensemble_predict_batch(ensemble_models, batch, device, prediction_mode)
        all_predictions.extend(preds)

    # 6. 保存结果
    print("\n预测完成，正在保存结果...")
    output_df = pd.DataFrame({
        'post_sequence': eval_df['post_sequence'],
        'suicide_risk': all_predictions
    })
    
    output_file_path = str(OUTPUTS_DIR / 'ANEWlytics.xlsx')
    try:
        output_df.to_excel(output_file_path, index=False, engine='openpyxl')
        print(f"结果已成功保存到: {output_file_path}")
    except Exception as e:
        print(f"保存Excel文件失败: {e}")