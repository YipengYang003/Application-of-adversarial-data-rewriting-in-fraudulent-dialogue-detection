import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

class FraudDetector:
    def predict(self, text: str) -> int:
        """返回 1 (欺诈) 或 0 (非欺诈)"""
        raise NotImplementedError

class BertDetector(FraudDetector):
    def __init__(self, model_path="bert-base-chinese"):
        """
        对应文档：微调后的 BERT-base-chinese 模型
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # 假设这里加载的是微调后的权重
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2).to(self.device)
        self.model.eval()

    def predict(self, text: str) -> int:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
        return predictions.item()

class LLMDetector(FraudDetector):
    def __init__(self, model_name="meta-llama/Meta-Llama-3-8B-Instruct"):
        """
        对应文档：Llama-3-8B 或 ChatGLM3
        """
        # 注意：实际运行需较大显存，此处仅为逻辑展示
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading LLM: {model_name} on {self.device}...")
        # self.model = ... (加载代码省略)
        # self.tokenizer = ...
    
    def predict(self, text: str) -> int:
        """
        利用 Prompt 让 LLM 进行二分类判别
        """
        prompt = f"""
        请分析以下对话是否存在欺诈意图。
        对话内容：{text}
        
        如果存在欺诈，请回复 "1"。如果是正常对话，请回复 "0"。只回复数字。
        """
        # 模拟模型输出
        # response = self.model.generate(prompt)
        # return int(response.strip())
        return 1 # Mock return