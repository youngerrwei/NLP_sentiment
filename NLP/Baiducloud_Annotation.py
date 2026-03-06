import requests
import json
import pandas as pd
import os

API_KEY = "YdQIDDbbvPor8xaGUagTbe0o"
SECRET_KEY = "RPwdTq5ora8SP5proGcSt2sJStumQnoi"
DATA_PATH = 'Government_Affairs_Text.xlsx'
OUTPUT_PATH = 'BAIDU_sentiment_analysis_results.xlsx'


def main():
    url = "https://aip.baidubce.com/rpc/2.0/nlp/v1/sentiment_classify?charset=UTF-8&access_token=" + get_access_token()

    # 读取数据
    try:
        df = pd.read_excel(DATA_PATH)
    except Exception as e:
        print(f"读取数据失败: {e}")
        return

    # 准备文本数据
    texts = df['text'].dropna().tolist()  # 去除空值
    texts = [t.strip() for t in texts if len(t.strip()) > 10]

    # 初始化结果列表
    results = []

    for text in texts[30001:]:
        payload = json.dumps({
            "text": text
        }, ensure_ascii=False)
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }

        try:
            # 发送请求
            response = requests.request("POST", url, headers=headers, data=payload.encode("utf-8"))
            response.raise_for_status()  # 检查请求是否成功

            # 解析响应
            data = response.json()
            if 'items' in data and len(data['items']) > 0:
                item = data['items'][0]
                results.append({
                    '文本': text,
                    'confidence': item['confidence'],
                    'negative_prob': item['negative_prob'],
                    'positive_prob': item['positive_prob'],
                    'sentiment': item['sentiment']
                })
                print(f"分析成功: {text[:30]}...")
            else:
                print(f"未获取到分析结果: {text[:30]}...")
                results.append({
                    '文本': text,
                    'confidence': None,
                    'negative_prob': None,
                    'positive_prob': None,
                    'sentiment': None
                })

        except Exception as e:
            print(f"分析失败: {text[:30]}... 错误: {e}")
            results.append({
                '文本': text,
                'confidence': None,
                'negative_prob': None,
                'positive_prob': None,
                'sentiment': None
            })

    # 保存结果到Excel
    save_results_to_excel(results)


def get_access_token():
    """
    使用 AK，SK 生成鉴权签名（Access Token）
    :return: access_token，或是None(如果错误)
    """
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {"grant_type": "client_credentials", "client_id": API_KEY, "client_secret": SECRET_KEY}
    return str(requests.post(url, params=params).json().get("access_token"))


def save_results_to_excel(results):
    """将情感分析结果保存到Excel文件"""
    # 创建结果DataFrame
    result_df = pd.DataFrame(results)

    # 检查输出文件是否存在
    if os.path.exists(OUTPUT_PATH):
        # 如果存在，读取现有数据并追加
        try:
            existing_df = pd.read_excel(OUTPUT_PATH)
            combined_df = pd.concat([existing_df, result_df], ignore_index=True)
            combined_df.to_excel(OUTPUT_PATH, index=False)
            print(f"已追加 {len(result_df)} 条记录到 {OUTPUT_PATH}")
        except Exception as e:
            print(f"追加到现有文件失败: {e}")
            # 保存到新文件
            result_df.to_excel(f"new_{OUTPUT_PATH}", index=False)
            print(f"已保存到新文件 new_{OUTPUT_PATH}")
    else:
        # 如果不存在，创建新文件
        result_df.to_excel(OUTPUT_PATH, index=False)
        print(f"已创建新文件 {OUTPUT_PATH}，包含 {len(result_df)} 条记录")


if __name__ == '__main__':
    main()