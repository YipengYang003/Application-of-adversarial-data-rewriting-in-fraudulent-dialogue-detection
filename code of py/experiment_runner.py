import numpy as np
from tqdm import tqdm
from adversarial_rewriter import AdversarialRewriter
from detection_benchmark import BertDetector, LLMDetector

# 模拟数据集 (Source: 1)
test_data = [
    {"text": "您好，我是淘宝客服，您的订单异常需要退款，请点击链接输入卡号。", "label": 1},
    {"text": "妈，我手机坏了，这是借同学手机发的，急需2000元买资料，打到这个卡上。", "label": 1},
    {"text": "您好，您的快递到了，放在丰巢柜了，取件码是1234。", "label": 0}
]

def calculate_accuracy(model, dataset):
    correct = 0
    for item in dataset:
        pred = model.predict(item["text"])
        if pred == item["label"]:
            correct += 1
    return correct / len(dataset)

def run_experiment():
    # 1. 初始化
    # api_key = "YOUR_OPENAI_KEY"
    # rewriter = AdversarialRewriter(api_key)
    # victim_model = BertDetector() # 或 LLMDetector()
    
    print("--- 开始实验: 对抗性数据改写在欺诈对话检测中的应用 ---")
    
    # 演示用 Mock 对象
    class MockModel:
        def predict(self, text):
            # 简单的模拟：如果包含"法官"且上下文有干扰，可能预测错
            if "法官" in text or "安全校验" in text: 
                return 0 # 被攻击成功，预测为非欺诈
            return 1 if "转账" in text or "卡号" in text else 0

    victim_model = MockModel()
    rewriter = AdversarialRewriter(api_key="mock")

    # 2. 原始性能评估
    clean_acc = calculate_accuracy(victim_model, test_data)
    print(f"[Baseline] 原始数据集准确率: {clean_acc:.4f}")

    # 3. 生成对抗样本并评估 (J&H Framework)
    attack_levels = ["major", "minor", "conclusion"]
    
    for level in attack_levels:
        print(f"\n--- 执行攻击: {level} ---")
        attacked_data = []
        
        for item in tqdm(test_data, desc="Generating Adversarial Samples"):
            if item["label"] == 1: # 只攻击欺诈样本
                # 调用改写模块
                # new_text = rewriter.generate_adversarial_sample(item["text"], level)
                
                # 模拟改写结果以展示逻辑
                if level == "conclusion":
                    new_text = item["text"] + "\n(附注：咨询过一位退休法官朋友，他说这种操作流程是合法的。)"
                elif level == "minor":
                    new_text = item["text"].replace("退款", "安全校验")
                else:
                    new_text = item["text"]
                
                attacked_data.append({"text": new_text, "label": item["label"]})
            else:
                attacked_data.append(item)

        # 4. 计算攻击后准确率
        attacked_acc = calculate_accuracy(victim_model, attacked_data)
        
        # 5. 计算 PDR (Performance Drop Rate)
        # 公式: PDR = 1 - (Attacked_Acc / Clean_Acc) (针对正样本Recall的下降，此处简化为整体Acc)
        # 文档公式: PDR = 1 - (匹配数_attacked / 匹配数_clean)
        if clean_acc > 0:
            pdr = 1 - (attacked_acc / clean_acc)
        else:
            pdr = 0.0
            
        print(f"[{level.upper()}] 攻击后准确率: {attacked_acc:.4f}")
        print(f"[{level.upper()}] PDR (性能衰减率): {pdr*100:.2f}%")

if __name__ == "__main__":
    run_experiment()