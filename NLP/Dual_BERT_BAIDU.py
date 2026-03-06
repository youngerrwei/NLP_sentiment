import os

import psutil
import torch, gc

gc.collect()
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# ================== 配置参数 ==================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 300  # 最大文本长度
BATCH_SIZE = 40  # 批处理大小
NUM_EPOCHS = 50  # 训练轮次
LEARNING_RATE = 5e-6  # 学习率
MODEL_NAME = '/home/weiziyang/bert-CHN'  # 使用中文BERT模型
MLM_FINETUNED_PATH = 'bert_mlm'
DATA_PATHS = ['BAIDU_sentiment_analysis_results.xlsx']  # 模型训练数据路径

INPUT_PATH = '2011-2019sample.xlsx'  # 待评分语句路径
OUTPUT_PATH = 'sentiment_scores.xlsx'  # 输出评分文件路径
DUMMY_TEXT = "[DUMMY]"  # 虚拟文本（用于填充双塔的B输入）


# ================== 双塔BERT回归模型（保留结构） ==================
class DualBertRegressor(torch.nn.Module):
    def __init__(self, pretrained_bert_path=None):
        super().__init__()
        # 共享参数的BERT双塔
        self.bert = BertModel.from_pretrained(
            pretrained_bert_path if pretrained_bert_path else MODEL_NAME,
            output_hidden_states=True
        )
        self.dropout = torch.nn.Dropout(0.3)
        self.regressor = torch.nn.Sequential(
            torch.nn.Linear(self.bert.config.hidden_size, 512),
            torch.nn.GELU(),
            torch.nn.LayerNorm(512),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 256),
            torch.nn.GELU(),
            torch.nn.LayerNorm(256),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, 1),
            torch.nn.Tanh()
        )

    def forward(self, input_ids_A, att_mask_A, input_ids_B, att_mask_B):
        # 编码文本A和B（允许B为虚拟文本）
        outputs_A = self.bert(input_ids=input_ids_A, attention_mask=att_mask_A)
        pooled_A = outputs_A.pooler_output
        score_A = self.regressor(pooled_A).squeeze()

        outputs_B = self.bert(input_ids=input_ids_B, attention_mask=att_mask_B)
        pooled_B = outputs_B.pooler_output
        score_B = self.regressor(pooled_B).squeeze()

        return score_A, score_B


# ================== 单文本数据集（构造虚拟文本对） ==================
class SingleTextDualDataset(Dataset):
    def __init__(self, df, tokenizer, dummy_text=DUMMY_TEXT):
        """
        输入数据为单文本，每个样本构造 (text, dummy_text) 文本对
        - text: 真实文本
        - dummy_text: 虚拟文本（填充B塔输入）
        """
        self.tokenizer = tokenizer
        self.texts = df['文本'].values
        self.dummy_text = dummy_text
        self.confidence = df['confidence'].values
        self.pos_prob = df['positive_prob'].values  # 正向概率（0-1）
        self.sentiment = df['sentiment'].values.astype(int)  # 情感类别（0/1/2）

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text_A = self.texts[idx]
        text_B = self.dummy_text  # B塔输入固定为虚拟文本

        # 编码文本A
        encoding_A = self.tokenizer.encode_plus(
            text_A,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 编码虚拟文本B（固定内容，可自定义）
        encoding_B = self.tokenizer.encode_plus(
            self.dummy_text,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids_A': encoding_A['input_ids'].flatten(),
            'att_mask_A': encoding_A['attention_mask'].flatten(),
            'input_ids_B': encoding_B['input_ids'].flatten(),
            'att_mask_B': encoding_B['attention_mask'].flatten(),
            'confidence': torch.tensor(self.confidence[idx], dtype=torch.float),
            'pos_prob': torch.tensor(self.pos_prob[idx], dtype=torch.float),
            'sentiment': torch.tensor(self.sentiment[idx], dtype=torch.long)
        }


# ================== 单文本双塔损失函数 ==================
class SingleDualLoss(torch.nn.Module):
    def __init__(self, gamma=0.5):
        super().__init__()
        self.gamma = gamma  # 分类损失权重
        self.mse_loss = torch.nn.MSELoss()  # 概率回归损失
        self.ce_loss = torch.nn.CrossEntropyLoss()  # 类别分类损失

    def forward(self, score_A, score_B, confidence, pos_prob, sentiment):
        """
        仅使用文本A的标注信息（B为虚拟文本，忽略其得分）
        """
        # 只关注文本A的得分（score_A），B的得分不参与损失计算
        score = score_A

        # ---------------------- 1. 概率回归损失 ----------------------
        pred_pos_prob = (score + 1) / 2  # Tanh输出转正向概率
        loss_mse = confidence * self.mse_loss(pred_pos_prob, pos_prob)

        # ---------------------- 2. 类别分类损失 ----------------------
        thresholds = torch.tensor([-0.3, 0.3], device=DEVICE)
        pred_class_logits = torch.stack([
            (score < thresholds[0]).float(),  # 负向 (0)
            ((score >= thresholds[0]) & (score <= thresholds[1])).float(),  # 中性 (1)
            (score > thresholds[1]).float()  # 正向 (2)
        ], dim=1)
        loss_ce = confidence * self.ce_loss(pred_class_logits, sentiment)

        # ---------------------- 3. 混合损失 ----------------------
        total_loss = (1 - self.gamma) * loss_mse + self.gamma * loss_ce
        return total_loss.mean()  # 对batch求平均

def print_memory_usage():
    process = psutil.Process(os.getpid())
    print(f"当前进程内存占用: {process.memory_info().rss / 1024 / 1024:.2f} MB")
    if torch.cuda.is_available():
        print(f"GPU {torch.cuda.current_device()} 内存占用: {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB")
        print(f"GPU {torch.cuda.current_device()} 缓存占用: {torch.cuda.memory_reserved() / 1024 / 1024:.2f} MB")

# ================== 训练流程 ==================
def train_model():
    # 读取单文本数据
    df = pd.DataFrame()
    for path in DATA_PATHS:
        temp_df = pd.read_excel(path)
        # 假设数据列名为：text, confidence, positive_prob, sentiment（需根据实际调整）
        required_columns = ['文本', 'confidence', 'positive_prob', 'sentiment']
        temp_df = temp_df[required_columns]
        df = pd.concat([df, temp_df], axis=0)

    df = df.dropna(subset=['文本', 'sentiment'])
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # 初始化组件
    tokenizer = BertTokenizer.from_pretrained(MLM_FINETUNED_PATH)
    model = DualBertRegressor(pretrained_bert_path=MLM_FINETUNED_PATH).to(DEVICE)
    loss_fn = SingleDualLoss(gamma=0.5)

    # 创建数据加载器（构造虚拟文本对）
    train_dataset = SingleTextDualDataset(train_df, tokenizer)
    val_dataset = SingleTextDualDataset(val_df, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # 优化器与调度器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    best_val_loss = float('inf')
    patience = 2
    no_improvement = 0

    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    for epoch in range(NUM_EPOCHS):

        print(f"\n=== Epoch {epoch + 1}/{NUM_EPOCHS} ===")
        print_memory_usage()

        model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            # 数据迁移（仅使用A塔的标注信息，B塔为虚拟文本）
            input_ids_A = batch['input_ids_A'].to(DEVICE)
            att_mask_A = batch['att_mask_A'].to(DEVICE)
            input_ids_B = batch['input_ids_B'].to(DEVICE)  # 虚拟文本的输入（不影响训练）
            att_mask_B = batch['att_mask_B'].to(DEVICE)
            confidence = batch['confidence'].to(DEVICE)
            pos_prob = batch['pos_prob'].to(DEVICE)
            sentiment = batch['sentiment'].to(DEVICE)

            # 前向传播（保留双塔输入，但仅A塔有真实文本）
            score_A, score_B = model(input_ids_A, att_mask_A, input_ids_B, att_mask_B)

            # 计算损失（仅使用score_A，忽略score_B）
            loss = loss_fn(score_A, score_B, confidence, pos_prob, sentiment)
            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            del input_ids_A, att_mask_A, input_ids_B, att_mask_B
            del confidence, pos_prob, sentiment, score_A, score_B, loss
            torch.cuda.empty_cache()

        avg_train_loss = total_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids_A = batch['input_ids_A'].to(DEVICE)
                att_mask_A = batch['att_mask_A'].to(DEVICE)
                input_ids_B = batch['input_ids_B'].to(DEVICE)
                att_mask_B = batch['att_mask_B'].to(DEVICE)
                confidence = batch['confidence'].to(DEVICE)
                pos_prob = batch['pos_prob'].to(DEVICE)
                sentiment = batch['sentiment'].to(DEVICE)

                score_A, _ = model(input_ids_A, att_mask_A, input_ids_B, att_mask_B)
                loss = loss_fn(score_A, None, confidence, pos_prob, sentiment)  # score_B设为None
                val_loss += loss.item()

                # 释放不再需要的张量
                del input_ids_A, att_mask_A, input_ids_B, att_mask_B
                del confidence, pos_prob, sentiment, score_A, loss
                torch.cuda.empty_cache()

        avg_val_loss = val_loss / len(val_loader)
        print(f'Epoch {epoch + 1}/{NUM_EPOCHS}')
        print(f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

        # 早停与模型保存
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model_DBert.pth')
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= patience:
                print(f"早停触发于第{epoch + 1}轮")
                break
        gc.collect()
        torch.cuda.empty_cache()
        print_memory_usage()

    print("训练完成，最佳模型已保存为 best_model_DBert.pth")
    return model


# ================== 预测部分（保留双塔输入格式） ==================
def predict_sentiment(texts, model, tokenizer, dummy_text=DUMMY_TEXT):
    model.eval()
    scores = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]
        # 构造虚拟文本对 (text, dummy_text)
        batch_inputs = []
        for text in batch_texts:
            encoding_A = tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=MAX_LEN,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            encoding_B = tokenizer.encode_plus(
                dummy_text,
                add_special_tokens=True,
                max_length=MAX_LEN,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            batch_inputs.append((encoding_A, encoding_B))

        # 合并批次
        input_ids_A = torch.cat([enc[0]['input_ids'] for enc in batch_inputs]).to(DEVICE)
        att_mask_A = torch.cat([enc[0]['attention_mask'] for enc in batch_inputs]).to(DEVICE)
        input_ids_B = torch.cat([enc[1]['input_ids'] for enc in batch_inputs]).to(DEVICE)
        att_mask_B = torch.cat([enc[1]['attention_mask'] for enc in batch_inputs]).to(DEVICE)

        with torch.no_grad():
            score_A, _ = model(input_ids_A, att_mask_A, input_ids_B, att_mask_B)
            scores.extend(score_A.cpu().numpy().tolist())
    return scores


def process_output(input_path, output_path):
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = DualBertRegressor().to(DEVICE)
    model.load_state_dict(torch.load('best_model_DBert.pth', map_location=DEVICE))

    df = pd.read_excel(input_path)
    valid_columns = ['留言内容', '回复内容', '评价内容']
    texts = []
    for col in valid_columns:
        texts.extend(df[col].dropna().astype(str).tolist())

    scores = predict_sentiment(texts, model, tokenizer)
    result_df = pd.DataFrame({'text': texts, 'sentiment_score': scores})
    result_df.to_excel(output_path, index=False)
    print(f"结果已保存至 {output_path}")


# ================== 主程序 ==================
if __name__ == "__main__":
    # 训练模型（首次运行时取消注释）
    train_model()

    # 预测并生成结果（训练完成后运行）
    if os.path.exists(INPUT_PATH):
        process_output(INPUT_PATH, OUTPUT_PATH)
    else:
        print(f"请准备待预测文本文件 {INPUT_PATH}")