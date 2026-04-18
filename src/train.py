import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import RobertaTokenizer, RobertaModel, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import time
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
OUTPUTS_DIR = ROOT / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# 设置随机种子确保可复现性
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

# 设备配置（自动检测GPU/CPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用计算设备: {device}")

# 1. 数据预处理模块
class SuicideRiskDataset(Dataset):
    def __init__(self, data, tokenizer, max_post_length=256, max_sequence_len=5):
        """
        数据集类，处理历史帖子序列
        :param data: 包含'post_sequence'和'suicide_risk'的DataFrame
        :param tokenizer: RoBERTa分词器
        :param max_post_length: 单条帖子的最大长度
        :param max_sequence_len: 用户帖子的最大数量（用于填充或截断）
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_post_length = max_post_length
        self.max_sequence_len = max_sequence_len  # <-- 新增参数
        self.prompt_template = "Assess the suicide risk of the following content: {} Risk level:"
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        posts = item['post_sequence']
        label = item['suicide_risk']
        
        # --- 核心修改部分 ---
        
        # 1. 截断帖子序列：如果帖子超过 max_sequence_len，只取最新的
        if len(posts) > self.max_sequence_len:
            posts = posts[-self.max_sequence_len:]
        
        input_ids_list = []
        attention_masks_list = []
        
        for post in posts:
            cleaned_post = re.sub(r'http\S+', '', post)
            cleaned_post = re.sub(r'[^a-zA-Z0-9\s]', '', cleaned_post)
            prompt_post = self.prompt_template.format(cleaned_post)
            
            encoded = self.tokenizer(
                prompt_post,
                truncation=True,
                max_length=self.max_post_length,
                padding='max_length',
                return_tensors='pt'
            )
            input_ids_list.append(encoded['input_ids'].squeeze(0))
            attention_masks_list.append(encoded['attention_mask'].squeeze(0))
            
        # 2. 填充帖子序列：如果帖子数量不足，用“空”帖子的编码来填充
        num_padding_posts = self.max_sequence_len - len(posts)
        if num_padding_posts > 0:
            # 创建一个全为 padding token 的编码
            # tokenizer.pad_token_id 通常是 1
            pad_input_id = torch.full((self.max_post_length,), self.tokenizer.pad_token_id, dtype=torch.long)
            # attention_mask 全为 0，表示这些都是填充，模型不需要关注
            pad_attention_mask = torch.zeros(self.max_post_length, dtype=torch.long)
            
            for _ in range(num_padding_posts):
                input_ids_list.append(pad_input_id)
                attention_masks_list.append(pad_attention_mask)

        # --- 修改结束 ---

        # 组合帖子的特征
        # 经过填充和截断后，这里的 list 长度永远是 max_sequence_len
        input_ids = torch.stack(input_ids_list)          # 形状永远是: [max_sequence_len, max_post_length]
        attention_masks = torch.stack(attention_masks_list)  # 形状永远是: [max_sequence_len, max_post_length]
        
        return {
            'input_ids': input_ids,
            'attention_masks': attention_masks,
            'labels': torch.tensor(label, dtype=torch.long)
        }
    
# 2. 模型架构（RoBERTa+CNN+LSTM）
class RoBERTaCNNLSTMClassifier(nn.Module):
    def __init__(self, num_classes=4, hidden_size=768, lstm_hidden=256, num_filters=128):
        super().__init__()
        # 基础RoBERTa模型（使用base版本适配8G显存）
        self.roberta = RobertaModel.from_pretrained(str(MODELS_DIR / 'mental'))
        
        # 冻结部分RoBERTa层（节省显存+防止过拟合）
        for param in list(self.roberta.parameters())[:-100]:  # 只微调最后4层
            param.requires_grad = False
        
        # CNN层：捕捉局部关键短语（如"take a knife"、"overdose"）
        self.conv1 = nn.Conv1d(hidden_size, num_filters, kernel_size=3)  # 3-gram短语
        self.conv2 = nn.Conv1d(hidden_size, num_filters, kernel_size=5)  # 5-gram短语
        
        # LSTM层：建模5条帖子的时序依赖（如风险升级趋势）
        self.lstm = nn.LSTM(
            input_size=hidden_size + 2*num_filters,  # 融合RoBERTa和CNN特征
            hidden_size=lstm_hidden,
            bidirectional=True,  # 同时捕捉过去→未来和未来→过去的依赖
            batch_first=True
        )
        
        # 分类头（带dropout防止过拟合）
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),  # 双向LSTM输出翻倍
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # 初始化自定义层权重
        self.init_weights()
    
    def init_weights(self):
        """初始化CNN和分类头权重"""
        for module in [self.conv1, self.conv2]:
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, input_ids, attention_masks):
        """
        前向传播
        :param input_ids: 形状 [batch_size, 5, 256]（5条帖子，每条256token）
        :param attention_masks: 形状 [batch_size, 5, 256]
        :return: 风险等级logits [batch_size, 4]
        """
        batch_size, num_posts, seq_len = input_ids.shape
        
        # 1. 处理每条帖子，提取增强特征
        post_features = []
        for i in range(num_posts):  # 遍历5条帖子
            # 取出单条帖子的输入
            post_input = input_ids[:, i, :]          # [batch_size, 256]
            post_mask = attention_masks[:, i, :]     # [batch_size, 256]
            
            # RoBERTa编码
            outputs = self.roberta(input_ids=post_input, attention_mask=post_mask)
            cls_feat = outputs.pooler_output         # [batch_size, 768]（全局特征）
            word_feats = outputs.last_hidden_state   # [batch_size, 256, 768]（词级特征）
            
            # CNN提取局部短语特征
            word_feats = word_feats.permute(0, 2, 1)  # 转换为 [batch_size, 768, 256] 适配CNN
            conv1_out = F.relu(self.conv1(word_feats))  # [batch_size, 128, 254]
            conv1_pool = F.max_pool1d(conv1_out, conv1_out.size(2)).squeeze(2)  # [batch_size, 128]
            
            conv2_out = F.relu(self.conv2(word_feats))  # [batch_size, 128, 252]
            conv2_pool = F.max_pool1d(conv2_out, conv2_out.size(2)).squeeze(2)  # [batch_size, 128]
            
            # 融合全局特征和局部特征
            combined_feat = torch.cat([cls_feat, conv1_pool, conv2_pool], dim=1)  # [batch_size, 768+256=1024]
            post_features.append(combined_feat)
        
        # 2. 时序建模（LSTM处理5条帖子的顺序依赖）
        seq_feats = torch.stack(post_features, dim=1)  # [batch_size, 5, 1024]
        lstm_out, _ = self.lstm(seq_feats)             # [batch_size, 5, 512]（双向256×2）
        
        # 3. 分类（取最后一条帖子的LSTM输出作为最终特征）
        final_feat = lstm_out[:, -1, :]  # [batch_size, 512]（最后一条帖子的特征最重要）
        logits = self.classifier(final_feat)  # [batch_size, 4]
        
        return logits
    
# 3. 类别不平衡优化（加权损失函数）
class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, weights):
        """
        加权交叉熵损失，提升少数类（如风险等级3）的权重
        :param weights: 类别权重，形状 [4]
        """
        super().__init__()
        self.weights = weights.to(device)
    
    def forward(self, logits, labels):
        # 基础交叉熵
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        # 应用类别权重（样本少的类别权重高）
        weighted_loss = ce_loss * self.weights[labels]
        return weighted_loss.mean()
    
# 4. 训练与评估模块
def train_model(model, train_loader, val_loader, optimizer, scheduler, loss_fn, num_epochs=30):
    """训练模型并返回最佳模型和训练历史"""
    history = {
        'train_loss': [], 'val_loss': [],
        'train_f1': [], 'val_f1': [],
        'train_acc': [], 'val_acc': []
    }
    best_val_f1 = 0.0
    best_model_path = str(OUTPUTS_DIR / 'best_model.pt')
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # 训练阶段
        model.train()
        train_loss, train_preds, train_labels = 0.0, [], []
        
        for batch in train_loader:
            # 数据移至设备
            input_ids = batch['input_ids'].to(device)
            masks = batch['attention_masks'].to(device)
            labels = batch['labels'].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            logits = model(input_ids, masks)
            loss = loss_fn(logits, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # 记录指标
            train_loss += loss.item() * input_ids.size(0)
            train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
        
        # 计算训练集指标
        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='weighted')
        
        # 验证阶段
        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                masks = batch['attention_masks'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(input_ids, masks)
                val_loss += loss_fn(logits, labels).item() * input_ids.size(0)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        # 计算验证集指标
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='weighted')
        
        # 保存历史记录
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        
        # 打印训练信息
        epoch_time = time.time() - start_time
        print(f"\nEpoch {epoch+1}/{num_epochs} | 耗时: {epoch_time:.2f}秒")
        print(f"训练: 损失={train_loss:.4f} | 准确率={train_acc:.4f} | F1={train_f1:.4f}")
        print(f"验证: 损失={val_loss:.4f} | 准确率={val_acc:.4f} | F1={val_f1:.4f}")
        
        # 保存最佳模型（基于验证集F1）
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"→ 保存最佳模型 (验证F1: {best_val_f1:.4f})")
    
    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))

    # ---------------------- 新增：绘制损失曲线 ----------------------
    plt.figure(figsize=(10, 6))
    epochs = range(1, num_epochs + 1)
    
    # 绘制训练损失和验证损失
    plt.plot(epochs, history['train_loss'], label='训练损失', marker='o', linestyle='-', color='b')
    plt.plot(epochs, history['val_loss'], label='验证损失', marker='s', linestyle='--', color='r')
    
    # 添加标题和标签
    plt.title('训练与验证损失曲线', fontsize=15)
    plt.xlabel('训练轮次 (Epoch)', fontsize=12)
    plt.ylabel('损失值', fontsize=12)
    plt.xticks(epochs)  # 显示每个epoch的刻度
    plt.grid(alpha=0.3)  # 添加网格线
    plt.legend(fontsize=12)  # 显示图例
    
    # 保存图片（可选）
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / 'loss_curve.png', dpi=300)
    plt.show()
    
    return model, history


def find_optimal_thresholds(model, val_loader):
    """为每个类别找到最佳阈值，提升少数类召回率"""
    model.eval()
    all_probs, all_labels = [], []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            masks = batch['attention_masks'].to(device)
            labels = batch['labels'].cpu().numpy()
            
            logits = model(input_ids, masks)
            probs = F.softmax(logits, dim=1).cpu().numpy()  # [batch_size, 4]
            
            all_probs.extend(probs)
            all_labels.extend(labels)
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    optimal_thresholds = np.zeros(4)  # 每个类别一个阈值
    
    # 为每个类别搜索最佳阈值（最大化F1）
    for cls in range(4):
        best_f1, best_thresh = 0.0, 0.5
        for thresh in np.arange(0.01, 1.0, 0.01):
            # 预测为当前类别如果概率超过阈值
            preds = (all_probs[:, cls] >= thresh).astype(int)
            actual = (all_labels == cls).astype(int)
            f1 = f1_score(actual, preds) if np.sum(actual) > 0 else 0
            
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
        
        optimal_thresholds[cls] = best_thresh
        print(f"类别{cls}最佳阈值: {best_thresh:.2f} (F1: {best_f1:.4f})")
    
    return optimal_thresholds

# 5. 主函数
import ast

def main():
    # 配置参数
    batch_size = 32
    num_epochs = 30
    max_post_length = 256
    learning_rate = 2e-5
    # 假设 seed 和 device 变量已在全局定义
    # seed = 42
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载数据（已修改为读取CSV文件）
    # Load data
    print("Loading data...")
    train_data_path = str(DATA_DIR / 'train_xiu.csv')
    if str(train_data_path).lower().endswith('.csv'):
        data = pd.read_csv(train_data_path, dtype=str)
        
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
        with open(train_data_path, 'rb') as f:
            data = pickle.load(f)

    # 2. 划分数据集（保持类别比例）
    train_df, temp_df = train_test_split(
        data, test_size=0.3, random_state=seed, stratify=data['suicide_risk']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed, stratify=temp_df['suicide_risk']
    )

    # 3. 初始化分词器和数据集
    print("初始化分词器和数据集...")
    tokenizer = RobertaTokenizer.from_pretrained(str(MODELS_DIR / 'mental'))
    train_dataset = SuicideRiskDataset(train_df, tokenizer, max_post_length)
    val_dataset = SuicideRiskDataset(val_df, tokenizer, max_post_length)
    test_dataset = SuicideRiskDataset(test_df, tokenizer, max_post_length)

    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 4. 计算类别权重（解决不平衡）
    class_counts = data['suicide_risk'].value_counts().sort_index()
    total_samples = len(data)
    class_weights = torch.FloatTensor([total_samples / count for count in class_counts]).to(device) # <--- 建议：将权重也移到device上
    print(f"类别权重（样本少的类别权重高）: {class_weights.cpu().numpy()}")

    # 5. 初始化模型和优化器
    print("初始化模型...")
    model = RoBERTaCNNLSTMClassifier().to(device)
    loss_fn = WeightedCrossEntropyLoss(class_weights) # 假设这个损失函数内部会处理device

    # 优化器和学习率调度器
    optimizer = AdamW(model.parameters(), lr=learning_rate, eps=1e-8)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    # 6. 训练模型
    print("开始训练...")
    model, history = train_model(
        model, train_loader, val_loader, optimizer, scheduler, loss_fn, num_epochs
    )

    # 7. 搜索最佳阈值（针对类别不平衡）
    print("\n搜索最佳分类阈值...")
    optimal_thresholds = find_optimal_thresholds(model, val_loader)

    # 8. 最终评估
    print("\n在测试集上评估...")
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            masks = batch['attention_masks'].to(device)
            labels = batch['labels'].cpu().numpy()

            logits = model(input_ids, masks)
            probs = F.softmax(logits, dim=1).cpu().numpy()

            # 应用最佳阈值预测
            for sample_probs in probs:
                pred = -1
                for cls in range(4):
                    if sample_probs[cls] >= optimal_thresholds[cls]:
                        pred = cls
                        break
                if pred == -1:  # 无类别超过阈值时取最高概率
                    pred = np.argmax(sample_probs)
                test_preds.append(pred)

            test_labels.extend(labels)

    # 打印评估报告
    print("\n测试集分类报告:")
    print(classification_report(test_labels, test_preds))
    print(f"加权F1分数: {f1_score(test_labels, test_preds, average='weighted'):.4f}")

    # 保存模型和阈值
    torch.save({
        'model_state_dict': model.state_dict(),
        'thresholds': optimal_thresholds
    }, str(OUTPUTS_DIR / 'suicide_risk_final_model.pt'))
    print(f"\n模型已保存至 {OUTPUTS_DIR / 'suicide_risk_final_model.pt'}")


if __name__ == "__main__":
    main()