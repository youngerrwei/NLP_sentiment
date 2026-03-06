import os
import torch, gc
gc.collect()
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from sympy.physics.units import temperature
import pandas as pd
from collections import Counter
import torch.cuda
from transformers import AutoModelForCausalLM, AutoTokenizer
import time


# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "/home/weiziyang/Qwen3-32B",
    device_map="balanced",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(
    "/home/weiziyang/Qwen3-32B",
    trust_remote_code=True
)


def compare_sentences(sentence_A, sentence_B):
    """比较两句话的情感倾向，返回1或2"""
    input_text = [f"""
    文本1：[{sentence_A}]  
    文本2：[{sentence_B}]
    要求：
    1. 判断哪个文本表达更积极正面的情感
    2. 答案只需1或2
    答案："""]

    inputs = tokenizer(input_text, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=1, temperature=0.01)


    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_text = decoded_output[len(input_text[0]):]


    # 提取第一个数字
    first_digit = None
    for char in generated_text:
        if char.isdigit():
            first_digit = char
            break

    print(first_digit)

    return first_digit if first_digit in ('1', '2') else None


def get_majority_vote(sentence_A, sentence_B, trials=1):
    """进行多次模型调用并取多数结果"""
    results = []
    for _ in range(trials):
        try:
            result = compare_sentences(sentence_A, sentence_B)
            if result:
                results.append(result)
            time.sleep(0.5)  # 避免请求过于频繁
        except Exception as e:
            # print(f"Error during model inference: {e}")
            continue

    if not results:
        return None

    # 统计结果并返回多数
    counter = Counter(results)
    return counter.most_common(1)[0][0]


def process_data(file_path, columns, output_file):
    """处理数据文件"""
    # 读取Excel文件
    df = pd.read_csv(file_path, usecols=columns)

    # 提取需要的列
    data = {col: df[col].dropna().astype(str).tolist()[20001:30000] for col in columns if col in df.columns}

    # 准备结果
    results = []

    # 对每列内部的内容生成两两组合
    for col_name, texts in data.items():
        count = 0
        for i in range(len(texts) - 1):
            sentence_A = texts[i]
            sentence_B = texts[i + 1]
            result = get_majority_vote(sentence_A, sentence_B)

            count += 1
            if count % 500 == 1:
                print(f'{count} / {len(texts) - 1} completed.')

            if result:
                results.append({
                    'Text_A': sentence_A,
                    'Text_B': sentence_B,
                    'Result': result
                })


    # 创建结果DataFrame并保存为Excel文件
    result_df = pd.DataFrame(results)

    # 使用ExcelWriter设置格式
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        result_df.to_excel(writer, index=False, sheet_name='Comparison Results')

        # 获取工作簿和工作表对象进行格式设置
        workbook = writer.book
        worksheet = writer.sheets['Comparison Results']

        # 设置列宽
        for column in ['A', 'B', 'C', 'D']:
            worksheet.column_dimensions[column].width = 30

    print(f"结果已保存到 {output_file}")

    return result_df


# 使用示例
if __name__ == "__main__":
    input_file = 'NLP/2023.csv'
    columns = ['留言内容']
    output_file = 'comparison_results_qwen3_14b_comm_2023.xlsx'
    # input_file = 'data2.xlsx'
    # columns = ['留言内容']
    # process_data(input_file, columns, output_file)
    # output_file1 = 'intra_column_comparison_results3_qwen3_temp0.xlsx'
    # input_file1 = 'data3.xlsx'
    # columns1 = ['留言内容']
    process_data(input_file, columns, output_file)