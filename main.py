
import os
from openai import OpenAI
from dotenv import load_dotenv

# 读取环境变量
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("请先配置 OPENAI_API_KEY")
    exit()

client = OpenAI(api_key=api_key)

print("我的第一个 AI Agent 已启动！")
print("输入 exit 可以退出。")

while True:
    question = input("\n你：")

    if question.lower() == "exit":
        print("再见！")
        break

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=question
    )

    print("\nAI：", response.output_text)
