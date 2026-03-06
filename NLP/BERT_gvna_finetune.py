import os
import torch
import gc
# 释放显存
gc.collect()
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import numpy as np
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForMaskedLM, DataCollatorForLanguageModeling
from torch.utils.data import Dataset, DataLoader


# 配置参数
# MODEL_NAME = '/home/weiziyang/bert-CHN'
MODEL_NAME = 'bert_mlm'
DATA_PATH = '2011-2019.csv'
# 'Government_Affairs_Text.xlsx'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 40
MAX_LEN = 512
MLM_PROB = 0.15
TRAIN_RATIO = 0.8  # 训练集比例

# 早停机制参数
PATIENCE = 2 # 验证损失没有改善时等待的epoch数
MIN_DELTA = 0.001  # 被视为改善的最小损失减少量
EARLY_STOPPING_ENABLED = True  # 是否启用早停机制

# 加载政务文本数据
def load_texts():
    df = pd.read_csv(DATA_PATH)  # 修改为read_excel以匹配.xlsx扩展名

    # 假设Excel中包含'text'列存放文本（根据实际情况修改列名）
    texts = df['留言内容'].dropna().tolist()  # 去除空值

    # 简单清洗：去除过短文本（根据业务需求调整）
    texts = [t.strip() for t in texts if len(t.strip()) > 20]

    return texts

# 自定义掩码策略的数据集
class CustomMLMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len, mlm_prob=0.15):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob
        self.vocab_size = len(tokenizer)
        self.special_tokens = set(tokenizer.all_special_tokens)  # 使用集合提高查询效率

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].flatten()
        labels = input_ids.clone()

        # 生成非特殊token的索引（排除特殊token和padding）
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        non_special_indices = [i for i, token in enumerate(tokens) if token not in self.special_tokens]

        # 关键修改：检查non_special_indices是否为空
        if not non_special_indices:
            # 如果没有非特殊token，创建一个空的掩码
            mask = torch.zeros_like(input_ids, dtype=torch.bool)
            labels[:] = -100  # 所有位置设为-100，表示忽略
        else:
            num_to_mask = max(1, int(len(non_special_indices) * self.mlm_prob))
            masked_indices = np.random.choice(non_special_indices, size=num_to_mask, replace=False)

            for i in masked_indices:
                if np.random.random() < 0.8:
                    input_ids[i] = self.tokenizer.mask_token_id
                elif np.random.random() < 0.9:
                    # 10%的概率用随机token替换
                    input_ids[i] = np.random.randint(0, self.vocab_size)
                # 剩下10%保持原token不变（已在labels中）

            # 创建掩码
            mask = torch.zeros_like(input_ids, dtype=torch.bool)
            mask[masked_indices] = True
            labels[~mask] = -100  # 未掩码的位置设为-100

        return {
            'input_ids': input_ids,
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': labels
        }

# 主流程
if __name__ == "__main__":
    # 加载数据
    all_texts = load_texts()
    train_texts, val_texts = train_test_split(
        all_texts,
        train_size=TRAIN_RATIO,
        random_state=42
    )

    # 初始化组件
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForMaskedLM.from_pretrained(MODEL_NAME).to(DEVICE)

    # 创建数据集
    train_dataset = CustomMLMDataset(train_texts, tokenizer, MAX_LEN, MLM_PROB)
    val_dataset = CustomMLMDataset(val_texts, tokenizer, MAX_LEN, MLM_PROB)

    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    # 训练配置
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    # 早停机制初始化
    best_val_loss = float('inf')
    early_stop_counter = 0
    best_model_state = None

    for epoch in range(50):
        # 训练阶段
        model.train()
        train_loss = 0
        train_iter = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        for batch in train_iter:
            inputs = batch['input_ids'].to(DEVICE)
            masks = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            outputs = model(inputs,
                            attention_mask=masks,
                            labels=labels)

            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            train_loss += loss.item()
            train_iter.set_postfix({'loss': loss.item()})

        # 验证阶段
        model.eval()
        val_loss = 0
        val_iter = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
        with torch.no_grad():
            for batch in val_iter:
                inputs = batch['input_ids'].to(DEVICE)
                masks = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)

                outputs = model(inputs,
                                attention_mask=masks,
                                labels=labels)

                val_loss += outputs.loss.item()
                val_iter.set_postfix({'loss': outputs.loss.item()})

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch + 1} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        # 早停机制检查
        if EARLY_STOPPING_ENABLED:
            if avg_val < best_val_loss - MIN_DELTA:
                best_val_loss = avg_val
                best_model_state = model.state_dict().copy()
                tokenizer.save_pretrained("bert_mlm")
                print(f"Model improved. Saved to 'bert_mlm'")
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                print(f"Validation loss did not improve. Counter: {early_stop_counter}/{PATIENCE}")
                if early_stop_counter >= PATIENCE:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
        else:
            # 如果没有启用早停，每次验证损失降低时保存模型
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                model.save_pretrained("bert_mlm")
                tokenizer.save_pretrained("bert_mlm")
                print(f"Model improved. Saved to 'bert_mlm'")

    # 如果启用了早停且找到了最佳模型，加载最佳模型状态
    if EARLY_STOPPING_ENABLED and best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.save_pretrained("bert_mlm")
        print("Best model loaded and saved.")

    print(f"Training completed. Best validation loss: {best_val_loss:.4f}")