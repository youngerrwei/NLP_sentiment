import os
import torch, gc
gc.collect()
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "/home/weiziyang/Qwen3-32B",
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(
    "/home/weiziyang/Qwen3-32B",
    trust_remote_code=True
)

sentence_A = ["东余杭路溧阳路口的居民过着旧社会的生活.每天到马桶·家中几个口月人挤在一我间十几平方的破说房子、下雨水天外面下大雨。房间内下下雨。这样的大都市不能相呼应。老百姓希望政府早日解决老百姓的苦难日子·"]
sentence_B = ["我县经济社会发展近年来取得的显著成效，得益于广大干部群众的辛勤付出、理解支持。今后我们将以更加积极的状态投入到本职工作中，为建设美好蒙城努力奋斗。感谢您对家乡发展给予的高度评价，欢迎您参与家乡建设。"]
input_sentence = [f"""
文本1：[{sentence_B}]  
文本2：[{sentence_A}]
要求：
1. 判断哪个文本表达更积极正面(表达感谢)的情感
2. 结果只需返回1或2
答案："""]
#input_sentence2 = [f'回答：\n问题：下面哪句的情感更积极。\n文本1：[{sentence_A}]；\n文本2：[{sentence_B}]，\n要求：只能回答1或2；\n选项：1，2；\n你的答案是（只能回答1或2）：']
inputs = tokenizer(input_sentence, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=1, temperature=0.01)
#inputs2 = tokenizer(input_sentence2, return_tensors="pt").to("cuda")
#outputs2 = model.generate(**inputs2, max_new_tokens=200)


decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
# 去掉输入文本，只保留模型生成的部分
generated_text = decoded_output[len(input_sentence[0]):]
print(generated_text)
#print("/")

#decoded_output2 = tokenizer.decode(outputs2[0], skip_special_tokens=True)
# 去掉输入文本，只保留模型生成的部分
#generated_text2 = decoded_output2[len(input_sentence2[0]):]

#print(generated_text2)

print("/")
print(decoded_output)
#print("/")
#print(decoded_output2)

first_digit = None
for char in generated_text:
    if char.isdigit():
        first_digit = char
        break

# first_digit2 = None
# for char in generated_text2:
#     if char.isdigit():
#         first_digit2 = char
#         break

print(first_digit)
# print(first_digit2)