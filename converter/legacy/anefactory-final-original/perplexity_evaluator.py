import torch
import torch.nn.functional as F
import json
import os
import subprocess
from tqdm.auto import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

class DataProcessor:
    def __init__(self):
        self.processors = {
            "neuralmagic/LLM_compression_calibration": self._process_neuralmagic,
            "openai/gsm8k": self._process_gsm8k,
        }

    def _process_neuralmagic(self, item):
        messages = [
            {'role': msg.get('role', 'user'), 'content': msg.get('content', '').strip()}
            for msg in item.get('messages', []) if msg.get('content', '').strip()
        ]
        return messages if len(messages) >= 2 else None

    def _process_gsm8k(self, item):
        question = item.get('question', '').strip()
        answer = item.get('answer', '').strip()
        return [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}] if question and answer else None

    def load_and_prepare_data(self, dataset_name, max_samples=50):
        if dataset_name not in self.processors:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
            
        if dataset_name == "openai/gsm8k":
            dataset = load_dataset(dataset_name, name="main", split="train")
        else:
            dataset = load_dataset(dataset_name, split="train")
        conversations = []
        for item in dataset:
            if len(conversations) >= max_samples:
                break
            processed = self.processors[dataset_name](item)
            if processed:
                processed.append({"role": "user", "content": ""})
                conversations.append(processed)
        return conversations

class PythonLogitsProvider:
    def __init__(self, device='cpu'):
        qwen3_path = "<VOLUME>/torchModels/Qwen3-0.6B"
        self.model = modeling_qwen3.Qwen3ForCausalLM.from_pretrained(
            qwen3_path,
            )
        self.model = self.model.to(device).eval()
        self.device = device

    def get_logits(self, token_ids):
        outputs = self.model(token_ids)
        return outputs.logits[:, :-1, :]
    
class NeModelLogitsProvider:
    def __init__(self):
        from ModelLoader import ModelLoader, OutputMode
        model_path = '<HOME>/code/0.6B-P4G32-H4G32-E4G32'
        model_loader = ModelLoader(model="qwen3", path=model_path, ptq=True)
        self.embed_model = model_loader.loadEmbFromSafeTensors()
        self.model = model_loader.loadTorchModel(outputMode=OutputMode.INTEGRATED_HEAD, inPrefill=True)

    def get_logits(self, token_ids):
        x = self.embed_model(token_ids)
        seqLen = token_ids.shape[1]  # sequence length
        mask = torch.triu(torch.ones(seqLen, seqLen), diagonal=1).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
        mask = mask.float() * -1e9  # Convert to attention mask values
        posIds = torch.arange(seqLen).unsqueeze(1)
        model_inputs = {
            'x': x,
            'mask': mask, 
            'posIds': posIds
        }
        res = self.model.forward(**model_inputs)
        logits = torch.concat([res[0][0], res[0][1], res[0][2]], dim=-1)
        return logits[:, :-1, :]

class SwiftLogitsProvider:
    def get_logits(self, conversation):
        self._save_conversation(conversation)
        if not self._run_swift_test():
            raise RuntimeError("Swift test execution failed.")
        return self._read_swift_logits()

    def _save_conversation(self, conversation, filepath="<HOME>/code/VectorSpace/Tests/VectorSpaceTests/Resources/test_messages.json"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conversation, f, indent=2, ensure_ascii=False)

    def _run_swift_test(self):
        try:
            result = subprocess.run(
                ['swift', 'test', '--filter', 'jsonMessageTest'],
                cwd='<HOME>/code/VectorSpace',
                capture_output=True, text=True, timeout=600, check=True
            )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"Error running Swift test: {e.stderr if hasattr(e, 'stderr') else e}")
            return False

    def _read_swift_logits(self, filepath='swiftLogitsTensor.json'):
        with open(filepath, 'r') as f:
            data = json.load(f)
        tensor = torch.tensor(data['data'], dtype=torch.float32).reshape(data['shape'])
        tensor = tensor[..., :-1, :].contiguous()
        tensor = tensor[:, :-13, :]
        return tensor

class PerplexityEvaluator:
    def __init__(self, max_length=2000, modes=['python', 'swift']):
        # Hardcoded tokenizer path
        qwen3_path = "<HOME>/code/0.6B-P4G32-H4G32-E4G32"
        self.tokenizer = AutoTokenizer.from_pretrained(qwen3_path)
        self.modes = modes
        self.data_processor = DataProcessor()
        self.max_length = max_length
        self.providerLookUp = {
            'python': PythonLogitsProvider,
            'swift': SwiftLogitsProvider,
            "nemodel": NeModelLogitsProvider
        }
        self.providers = {}
        self.buildProviders()

    def buildProviders(self):
        for mode in self.modes:
            self.providers[mode] = self.providerLookUp[mode]()

    def _calculate_perplexity(self, logits, labels):
        if logits is None or labels is None:
            return float('inf')
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        return torch.exp(loss).item()

    def evaluate(self, dataset_name, max_samples=50):
        conversations = self.data_processor.load_and_prepare_data(dataset_name, max_samples)
        modes = self.modes
        results = {mode: [] for mode in modes}
        results['conversation_lengths'] = []
        
        for convo in tqdm(conversations, desc=f"Evaluating on {dataset_name}"):
            full_tokens = self.tokenizer.apply_chat_template(convo, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
            if full_tokens.shape[1] > self.max_length:
                continue
            
            results['conversation_lengths'].append(len(full_tokens))
            token_ids = full_tokens[:, :-13]
            labels = token_ids[:, 1:]
            
            for mode in modes:
                provider = self.providers[mode]
                if mode == 'swift':
                    logits = provider.get_logits(convo)
                else:
                    logits = provider.get_logits(token_ids)
                
                assert logits.shape[1] == labels.shape[1], f"Shape mismatch in {mode} mode. {logits.shape[1]}, {labels.shape[1]}"
                
                ppl = self._calculate_perplexity(logits, labels)
                results[mode].append(ppl)


        results['total_conversations'] = len(results[modes[0]]) if modes else 0
        return results
