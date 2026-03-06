import os

import numpy as np
import torch, gc
from tqdm import tqdm

gc.collect()
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
from sklearn.model_selection import train_test_split

# ================== 配置参数 ==================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 512  # 最大文本长度
BATCH_SIZE = 32  # 批处理大小
NUM_EPOCHS = 40  # 增加训练轮次
LEARNING_RATE = 1e-6  # 学习率
MODEL_NAME = '/home/weiziyang/bert-CHN'  # 使用中文BERT模型
MLM_FINETUNED_PATH = '/home/weiziyang/code/NLP1/NLP/bert_mlm'

DATA_PATHS = ['/home/weiziyang/code/NLP1/NLP/intra_column_comparison_results1_qwen3_temp0_14b.xlsx',
            '/home/weiziyang/code/NLP1/NLP/intra_column_comparison_results2_qwen3_temp0_14b.xlsx',
            '/home/weiziyang/code/NLP1/NLP/intra_column_comparison_results3_qwen3_temp0_14b.xlsx',
            '/home/weiziyang/code/NLP1/NLP/intra_column_comparison_results_qwen2.5.xlsx',
            '/home/weiziyang/code/NLP1/NLP/intra_column_comparison_results_trial3_qwen3.xlsx'
              ]  # 模型训练数据路径

INPUT_PATH = '/home/weiziyang/code/NLP1/NLP/2023.csv'  # 待评分语句路径
OUTPUT_PATH = '/home/weiziyang/code/NLP1/NLP/sentiment_scores_2023.csv'  # 输出评分文件路径
INPUT_PATH2 = '/home/weiziyang/code/NLP1/NLP/2011-2019.csv'  # 待评分语句路径
OUTPUT_PATH2 = '/home/weiziyang/code/NLP1/NLP/sentiment_scores_2011-2019.csv'  # 输出评分文件路径
INPUT_PATH3 = '/home/weiziyang/code/NLP1/NLP/2020-2022.csv'  # 待评分语句路径
OUTPUT_PATH3 = '/home/weiziyang/code/NLP1/NLP/sentiment_scores_2020-2022.csv'  # 输出评分文件路径

CONTRAST_MODEL = '/home/weiziyang/code/NLP1/NLP/Path/best_model_DBert.pth'

DATASET_PATH1 = '/home/weiziyang/code/NLP1/NLP/dataset_5.xlsx'
EPOCHES1 = 20  # 训练轮次
LR1 = 5e-7  # 学习率
FINETUNE_MODEL1 = '/home/weiziyang/code/NLP1/NLP/Path/DBert_finetune1.pth'

DATASET_PATH2 = '/home/weiziyang/code/NLP1/NLP/dataset_kimi5.xlsx'
EPOCHES2 = 20  # 训练轮次
LR2 = 5e-7  # 学习率
FINETUNE_MODEL2 = '/home/weiziyang/code/NLP1/NLP/Path/DBert_finetune2.pth'

DATASET_PATH3 = '/home/weiziyang/code/NLP1/NLP/BAIDU_sentiment_analysis_results.xlsx'
EPOCHES3 = 20  # 训练轮次
LR3 = 5e-7  # 学习率
FINETUNE_MODEL3 = '/home/weiziyang/code/NLP1/NLP/Path/DBert_finetune3.pth'


# ================== 双塔BERT回归模型 ==================
class DualBertRegressor(torch.nn.Module):
    def __init__(self, pretrained_bert_path=None):
        super().__init__()
        # 共享参数的BERT双塔
        self.bert = BertModel.from_pretrained(
            pretrained_bert_path if pretrained_bert_path else MODEL_NAME,
            output_hidden_states=True
        )
        # 回归输出层（Tanh激活约束输出到[-1,1]）
        self.dropout = torch.nn.Dropout(0.3)  # 添加Dropout层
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
        # 编码文本A
        outputs_A = self.bert(input_ids=input_ids_A, attention_mask=att_mask_A)
        pooled_A = outputs_A.pooler_output  # 使用池化输出
        score_A = self.regressor(pooled_A).squeeze()  # [batch_size]

        # 编码文本B
        outputs_B = self.bert(input_ids=input_ids_B, attention_mask=att_mask_B)
        pooled_B = outputs_B.pooler_output
        score_B = self.regressor(pooled_B).squeeze()

        return score_A, score_B

    def predict_single(self, input_ids, att_mask):
        """处理单文本输入，用于第二阶段微调"""
        outputs = self.bert(input_ids=input_ids, attention_mask=att_mask)
        pooled = outputs.pooler_output
        score = self.regressor(pooled).squeeze()  # 输出情感得分（-1~1）

        return score


# ================== 第一阶段数据集(句子 | 句子 | 0/1) ==================
class ComparisonDataset(Dataset):
    def __init__(self, df, tokenizer):
        """
        - textA: 文本A
        - textB: 文本B
        - label: 1表示A更正面，2表示B更正面
        """
        self.tokenizer = tokenizer
        self.texts_A = df[('Text_A')].values
        self.texts_B = df['Text_B'].values
        self.labels = df['Result'].values - 1

    def __len__(self):
        return len(self.texts_A)

    def __getitem__(self, idx):
        while self.texts_A[idx] == self.texts_B[idx]:
            idx = (idx + 1) % len(self)

        # 编码文本A
        encoding_A = self.tokenizer.encode_plus(
            self.texts_A[idx],
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 编码文本B
        encoding_B = self.tokenizer.encode_plus(
            self.texts_B[idx],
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
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ================== 第二阶段数据集(句子 | label) ==================
class SentimentDataset(Dataset):
    def __init__(self, df, tokenizer):
        """
        - text: 文本
        - label: 0表示负面，1表示正面
        """
        self.tokenizer = tokenizer
        self.texts = df['text'].values
        self.labels = df['label'].values

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 编码文本
        encoding = self.tokenizer.encode_plus(
            self.texts[idx],
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'att_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.float)
        }


# ================== 百度标注数据集（句子 | conf | pos_prob | neg_prob | label） ==================
class SingleTextDualDataset(Dataset):
    def __init__(self, df, tokenizer):
        """
        输入数据为单文本
        - text: 真实文本
        """
        self.tokenizer = tokenizer
        self.texts = df['文本'].values
        self.confidence = df['confidence'].values
        self.pos_prob = df['positive_prob'].values  # 正向概率（0-1）
        self.sentiment = df['sentiment'].values.astype(int)  # 情感类别（0/1/2）

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        # 编码文本
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'att_mask': encoding['attention_mask'].flatten(),
            'confidence': torch.tensor(self.confidence[idx], dtype=torch.float),
            'pos_prob': torch.tensor(self.pos_prob[idx], dtype=torch.float),
            'sentiment': torch.tensor(self.sentiment[idx], dtype=torch.long)
        }


# ================== 第一阶段损失函数 ==================
class HybridLoss(torch.nn.Module):
    def __init__(self, alpha=0.6, boundary_weight=0.1):
        super().__init__()
        self.alpha = alpha  # 对比损失权重
        self.boundary_weight = boundary_weight  # 边界约束权重
        self.rank_loss = torch.nn.MarginRankingLoss(margin=0.3)  # 排序损失
        self.mse_loss = torch.nn.MSELoss()  # 回归损失

    def forward(self, score_A, score_B, labels):
        # 转换标签为1/-1格式（A更好为1，B更好为-1）
        target = -2 * labels + 1  # 将0/1转换为-1/1

        # 对比损失（希望score_A - score_B与target符号一致）
        loss_contrast = self.rank_loss(score_A, score_B, target.float())

        # 伪标签回归（允许绝对得分在合理范围）
        pseudo_A = target.float()  # A的相对得分（-1/1）
        pseudo_B = -pseudo_A  # B的相对得分
        loss_mse = (self.mse_loss(score_A, pseudo_A) +
                    self.mse_loss(score_B, pseudo_B)) / 2

        # 边界约束损失（促使得分接近±1）
        boundary_penalty = torch.mean(1 - torch.abs(score_A)) + torch.mean(1 - torch.abs(score_B))
        boundary_penalty *= self.boundary_weight

        # 混合损失
        return self.alpha * loss_contrast + (1 - self.alpha) * loss_mse + boundary_penalty


# ================== 损失函数 labels 0/1 ==================
class SentimentCalibrationLoss(torch.nn.Module):
    def __init__(self):
        """仅保留极性分类损失，移除边界区分度约束"""
        super().__init__()
        self.bce_loss = torch.nn.BCEWithLogitsLoss()  # 直接使用二分类损失（自动处理符号）

    def forward(self, scores, labels):
        """
        参数:
            scores: 模型输出的原始得分（无需激活函数，BCEWithLogitsLoss内部包含sigmoid）
            labels: 0/1标签（0=负面，1=正面）
        """
        return self.bce_loss(scores, labels)  # 直接通过二分类损失约束符号方向


# ================== 损失函数 labels -2,-1,0,1,2 ==================
class SentimentMultiClassLoss(torch.nn.Module):
    def __init__(self, label_smoothing=0.1, sign_weight=0.2):
        super().__init__()
        self.num_classes = 5
        self.class_centers = torch.tensor([-0.8, -0.4, 0.0, 0.4, 0.8], device=DEVICE)
        self.ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.sign_weight = sign_weight
        self.class_sign = torch.tensor([-1, -1, 0, 1, 1], device=DEVICE, dtype=torch.float)

    def forward(self, scores, labels):
        class_indices = (labels + 2).long()

        # 1. 多类别分类损失 - 改用直接计算差值的方式
        scores_expanded = scores.unsqueeze(1).expand(-1, self.num_classes)  # (batch_size, 5)
        centers_expanded = self.class_centers.unsqueeze(0).expand(scores.size(0), -1)  # (batch_size, 5)
        distances = torch.abs(scores_expanded - centers_expanded)  # 计算L1距离
        class_logits = -distances  # 转换为logits（距离越小，logit越大）
        classification_loss = self.ce_loss(class_logits, class_indices)

        # 2. 符号损失（保持不变）
        target_signs = self.class_sign[class_indices]
        non_neutral_mask = (target_signs != 0).float()
        sign_loss = non_neutral_mask * torch.exp(-target_signs * scores)
        sign_loss = sign_loss.sum() / (non_neutral_mask.sum() + 1e-9)

        # 3. 组合损失
        total_loss = classification_loss + self.sign_weight * sign_loss
        return total_loss


# ================== 损失函数 conf pos_prob 0/1/2 ==================
class SingleDualLoss(torch.nn.Module):
    def __init__(self, gamma=0.5):
        super().__init__()
        self.gamma = gamma  # 分类损失权重
        self.mse_loss = torch.nn.MSELoss()  # 概率回归损失
        self.ce_loss = torch.nn.CrossEntropyLoss()  # 类别分类损失

    def forward(self, score, confidence, pos_prob, sentiment):
        """
        仅使用文本A的标注信息
        """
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


# ================== 对比训练流程(无初始pth) ==================
def train_model():
    print("开始对比训练...")
    # 读取数据（输入XLSX）
    df = pd.DataFrame()

    for path in DATA_PATHS:
        temp_df = pd.read_excel(path)
        df = pd.concat([df, temp_df], axis=0)

    # 过滤Text_A和Text_B相同的数据
    df = df[df['Text_A'] != df['Text_B']]

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # 初始化组件
    tokenizer = BertTokenizer.from_pretrained(MLM_FINETUNED_PATH)
    model = DualBertRegressor(pretrained_bert_path=MLM_FINETUNED_PATH).to(DEVICE)

    # 创建数据加载器
    train_dataset = ComparisonDataset(train_df, tokenizer)
    val_dataset = ComparisonDataset(val_df, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # 优化器与调度器
    optimizer = AdamW(model.parameters(),
                      lr=LEARNING_RATE,
                      weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    loss_fn = HybridLoss()

    # 训练循环
    best_val_loss = float('inf')
    patience = 2
    no_improvement = 0
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            # 迁移数据到设备
            input_ids_A = batch['input_ids_A'].to(DEVICE)
            att_mask_A = batch['att_mask_A'].to(DEVICE)
            input_ids_B = batch['input_ids_B'].to(DEVICE)
            att_mask_B = batch['att_mask_B'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            # 前向传播
            score_A, score_B = model(input_ids_A, att_mask_A, input_ids_B, att_mask_B)

            # 计算损失
            loss = loss_fn(score_A, score_B, labels).mean()
            total_loss += loss.item()

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids_A = batch['input_ids_A'].to(DEVICE)
                att_mask_A = batch['att_mask_A'].to(DEVICE)
                input_ids_B = batch['input_ids_B'].to(DEVICE)
                att_mask_B = batch['att_mask_B'].to(DEVICE)
                labels = batch['label'].to(DEVICE)

                score_A, score_B = model(input_ids_A, att_mask_A, input_ids_B, att_mask_B)

                loss = loss_fn(score_A, score_B, labels).mean()
                val_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        print(f'Epoch {epoch + 1}/{NUM_EPOCHS}')
        print(f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), CONTRAST_MODEL)
        else:
            no_improvement += 1
            if no_improvement >= patience:
                print(f"早停触发于第{epoch + 1}轮")
                break

    print(f"对比训练完成，最佳模型已保存为{CONTRAST_MODEL}")
    return model


# ================ 微调训练流程(有初始pth) ==================
def finetune_model(type, train_dataset, base_pth, save_pth, epoches_ft, lr_ft):
    """使用标注了极性的数据进行第二阶段微调"""
    print(f"开始微调(type = {type})...")

    # 加载第一阶段训练好的模型
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = DualBertRegressor().to(DEVICE)
    model.load_state_dict(torch.load(base_pth, map_location=DEVICE))


    # 第二阶段微调的损失函数
    if type == '0':
        loss_fn = SingleDualLoss()
        # 读取训练数据
        df = pd.read_excel(train_dataset)
        df = df.dropna()
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

        # 创建数据加载器
        train_dataset = SingleTextDualDataset(train_df, tokenizer)
        val_dataset = SingleTextDualDataset(val_df, tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

        # 优化器与调度器
        optimizer = AdamW(model.parameters(),
                          lr=lr_ft,
                          weight_decay=0.01)
        total_steps = len(train_loader) * epoches_ft
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )

        # 微调循环
        best_val_loss = float('inf')
        patience = 2
        no_improvement = 0

        for epoch in range(epoches_ft):
            model.train()
            total_loss = 0

            for batch in train_loader:
                optimizer.zero_grad()

                # 迁移数据到设备
                input_ids = batch['input_ids'].to(DEVICE)
                att_mask = batch['att_mask'].to(DEVICE)
                confidence = batch['confidence'].to(DEVICE)
                pos_prob = batch['pos_prob'].to(DEVICE)
                sentiment = batch['sentiment'].to(DEVICE)

                # 前向传播
                scores = model.predict_single(input_ids, att_mask)

                # 计算损失
                loss = loss_fn(scores, confidence, pos_prob, sentiment).mean()
                total_loss += loss.item()

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            # 验证阶段
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(DEVICE)
                    att_mask = batch['att_mask'].to(DEVICE)
                    confidence = batch['confidence'].to(DEVICE)
                    pos_prob = batch['pos_prob'].to(DEVICE)
                    sentiment = batch['sentiment'].to(DEVICE)

                    scores = model.predict_single(input_ids, att_mask)
                    loss = loss_fn(scores, confidence, pos_prob, sentiment).mean()
                    val_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            print(f'Epoch {epoch + 1}/{epoches_ft}')
            print(f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), save_pth)
            else:
                no_improvement += 1
                if no_improvement >= patience:
                    print(f"早停触发于第{epoch + 1}轮")
                    break

        print(f"微调完成，最佳模型已保存为{save_pth}")

    else:
        loss_fn = SentimentMultiClassLoss()
        # 读取训练数据
        df = pd.read_excel(train_dataset)
        df = df.dropna()
        print(len(df))
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

        # 创建数据加载器
        train_dataset = SentimentDataset(train_df, tokenizer)
        val_dataset = SentimentDataset(val_df, tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

        # 优化器与调度器
        optimizer = AdamW(model.parameters(),
                          lr=lr_ft,
                          weight_decay=0.01)
        total_steps = len(train_loader) * epoches_ft
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )

        # 微调循环
        best_val_loss = float('inf')
        patience = 2
        no_improvement = 0

        for epoch in range(epoches_ft):
            model.train()
            total_loss = 0

            for batch in train_loader:
                optimizer.zero_grad()

                # 迁移数据到设备
                input_ids = batch['input_ids'].to(DEVICE)
                att_mask = batch['att_mask'].to(DEVICE)
                labels = batch['label'].to(DEVICE)

                # 前向传播
                scores = model.predict_single(input_ids, att_mask)

                # 计算损失
                loss = loss_fn(scores, labels).mean()
                total_loss += loss.item()

                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            # 验证阶段
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(DEVICE)
                    att_mask = batch['att_mask'].to(DEVICE)
                    labels = batch['label'].to(DEVICE)

                    scores = model.predict_single(input_ids, att_mask)
                    loss = loss_fn(scores, labels).mean()
                    val_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            print(f'Epoch {epoch + 1}/{epoches_ft}')
            print(f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), save_pth)
            else:
                no_improvement += 1
                if no_improvement >= patience:
                    print(f"早停触发于第{epoch + 1}轮")
                    break

        print(f"微调完成，最佳模型已保存为{save_pth}")

    return model


# ======================= 批量预测 =======================
def predict_sentiment(texts, model, tokenizer):
    """
    输入：文本列表
    输出：情感得分列表
    """
    model.eval()
    scores = []

    # 分批处理
    for i in tqdm(
    range(0, len(texts), BATCH_SIZE),  # 迭代范围
    desc="Processing Batches",         # 进度条描述
    unit="batch",                      # 单位标签
    total=len(texts)//BATCH_SIZE + (1 if len(texts)%BATCH_SIZE !=0 else 0),  # 总批次数
    colour='green'                     # 进度条颜色
    ):
        batch_texts = texts[i:i + BATCH_SIZE]

        # 编码文本
        encoding = tokenizer.batch_encode_plus(
            batch_texts,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        ).to(DEVICE)

        # 前向传播
        with torch.no_grad():
            outputs = model.bert(**encoding)
            pooled = outputs.pooler_output
            batch_scores = model.regressor(pooled).squeeze().cpu().numpy()

        scores.extend(batch_scores.tolist())

    return scores


# 生成统计报告（适配多列评分结构）
def generate_stats_report(df):
    # 收集所有评分（忽略NaN）
    all_scores = pd.concat([
        df['留言内容评分'].dropna(),
        df['回复内容评分'].dropna(),
        df['评价内容评分'].dropna()
    ])

    # 计算关键指标
    total_count = len(all_scores)
    mean_score = all_scores.mean()
    std_dev = all_scores.std()
    extreme_positive = (all_scores > 0.8).mean()
    extreme_negative = (all_scores < -0.8).mean()
    neutral_range = ((all_scores >= -0.3) & (all_scores <= 0.3)).mean()

    # 生成报告模板
    stats_report = f"""
    ===== 情感评分统计报告 =====
    有效评分总量：{total_count:,}
    平均得分：{mean_score:.3f}
    标准差：{std_dev:.3f}
    极端正向比例（>0.8）：{extreme_positive:.2%}
    极端负向比例（<-0.8）：{extreme_negative:.2%}
    中性区间比例（-0.3~0.3）：{neutral_range:.2%}

    === 分项统计 ===
    留言内容统计：
      • 有效数量：{df['留言内容评分'].count():,}
      • 平均分：{df['留言内容评分'].mean():.3f}

    回复内容统计：
      • 有效数量：{df['回复内容评分'].count():,}
      • 平均分：{df['回复内容评分'].mean():.3f}

    评价内容统计：
      • 有效数量：{df['评价内容评分'].count():,}
      • 平均分：{df['评价内容评分'].mean():.3f}
    """
    return stats_report


# ================== 待预测数据处理并预测 ====================
def process_output(input_path, output_path, model_path):
    """
    输入：包含待预测文本的csv文件（目标列为"留言内容", "回复内容", "评价内容"）
    输出：在原csv文件右侧添加三列评分的csv文件（保留原数据，NaN保持不变）
    """
    # 加载模型（假设MODEL_NAME和DEVICE已在全局定义）
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = DualBertRegressor().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()  # 切换到推理模式

    # 读取Excel数据
    df = pd.read_csv(input_path)

    # 定义目标列
    target_columns = ['留言内容', '回复内容', '评价内容']
    valid_columns = [col for col in target_columns if col in df.columns]

    # 对每个有效列单独处理
    for col in valid_columns:
        # 提取当前列的非空文本（保留原始顺序）
        text_series = df[col].dropna().astype(str)
        texts = text_series.tolist()

        # 预测得分（假设predict_sentiment返回与输入等长的数值列表，异常值为np.nan）
        scores = predict_sentiment(texts, model, tokenizer)

        # 校验长度一致性（防止预测结果与原文数量不匹配）
        if len(scores) != len(texts):
            raise ValueError(f"列 '{col}' 预测结果长度({len(scores)})与文本数量({len(texts)})不匹配")

        # 初始化评分列为NaN（保持与原数据同长度）
        df[f'{col}评分'] = np.nan

        # 定位非空文本的原始索引（关键：确保评分对齐原始数据位置）
        non_na_indices = text_series.index

        # 填充有效评分（仅修改非空位置）
        df.loc[non_na_indices, f'{col}评分'] = scores

    # 保存结果到新路径（保留原文件，输出为新文件）
    df.to_csv(output_path, index=False)
    print(f"结果已保存至 {output_path}")

    # 生成统计报告# 新增报告生成
    # print(generate_stats_report(df))


# ================== 主程序 ==================
if __name__ == "__main__":
    # 训练模型
    # train_model()
    # finetune_model('5', DATASET_PATH1, CONTRAST_MODEL, FINETUNE_MODEL1, EPOCHES1, LR1)
    # finetune_model('5', DATASET_PATH2, FINETUNE_MODEL1, FINETUNE_MODEL2, EPOCHES2, LR2)
    # finetune_model('0', DATASET_PATH3, FINETUNE_MODEL2, FINETUNE_MODEL3, EPOCHES3, LR3)

    # 使用示例
    if os.path.exists(INPUT_PATH):
        process_output(INPUT_PATH, OUTPUT_PATH, FINETUNE_MODEL3)
    else:
        print(f"请准备待预测文本文件{INPUT_PATH}")
    if os.path.exists(INPUT_PATH2):
        process_output(INPUT_PATH2, OUTPUT_PATH2, FINETUNE_MODEL3)
    else:
        print(f"请准备待预测文本文件{INPUT_PATH2}")
    if os.path.exists(INPUT_PATH3):
        process_output(INPUT_PATH3, OUTPUT_PATH3, FINETUNE_MODEL3)
    else:
        print(f"请准备待预测文本文件{INPUT_PATH3}")