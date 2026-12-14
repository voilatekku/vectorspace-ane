# Source-code excerpts used as evidence for units, definitions and decodings

Each block is a verbatim excerpt of the stated file at the stated commit of the
author's original (private) repository.  `Lnnn:` prefixes are the ORIGINAL line
numbers.  Absolute local paths are replaced by
`[elided: absolute local path]/<last component>`; nothing else is changed.
These excerpts are evidence only; the released code lives elsewhere in this
repository and may have different line numbers.

## converter-seqlen-comment

`AneFactory/converter.py` lines 11-18 at commit `c10fd50` (file last modified by `c10fd50`, 2026-08-29)

```
L11: class Converter:
L12:     # For Mac:
L13:     # appears to have a top limit for ane. During test, 16000 Ok, 16834 not OK
L14:     # shape tested that are ok [64, 2048]. [64, 1024, 4000, 16000], [64, 256, 1024, 2048, 8000, 16000], [64, 256, 512, 1024, 2048, 4000, 8000, 16000]
L15:     # it appears that the more options it provide, the longer the initial load takes, but TODO: further testing is needed
L16:     
L17:     # For iPhone 14
L18:     # looks like max length is between 10000 and 12000. In crease in uncached load with seqLen length is linear.
```

## converter-seqlen-comment-july-snapshot

`vscoreml/converter.py` lines 11-18 at commit `2422c1c` (file last modified by `7d39d21`, 2025-07-05)

```
L11: class Converter:
L12:     # For Mac:
L13:     # appears to have a top limit for ane. During test, 16000 Ok, 16834 not OK
L14:     # shape tested that are ok [64, 2048]. [64, 1024, 4000, 16000], [64, 256, 1024, 2048, 8000, 16000], [64, 256, 512, 1024, 2048, 4000, 8000, 16000]
L15:     # it appears that the more options it provide, the longer the initial load takes, but TODO: further testing is needed
L16:     
L17:     # For iPhone 14
L18:     # looks like max length is between 10000 and 12000. In crease in uncached load with seqLen length is linear.
```

## palettizer-calibration-config

`AneFactory/converter.py` lines 292-313 at commit `c10fd50` (file last modified by `c10fd50`, 2026-08-29)

```
L292:     def palettize_torch_model(self, torch_model):
L293:         from coremltools.optimize.torch.palettization import (SKMPalettizer, SKMPalettizerConfig)
L294:         import torch.nn.functional as F
L295:         from wa8a import DecoderDataIterator
L296: 
L297:         palettization_config = SKMPalettizerConfig.from_dict(
L298:             {
L299:                 "global_config": {
L300:                     "n_bits": 4,
L301:                 },
L302:                 "calibration_nsamples": 16,
L303:             }
L304:         )
L305: 
L306:         loss_fn = nn.CrossEntropyLoss(ignore_index=0)
L307:         calibration_data = DecoderDataIterator()
L308: 
L309:         palettizer = SKMPalettizer(torch_model, palettization_config)
L310:         def loss_fn(model, data):
L311:             return data["loss"]
L312:         palettized_torch_model = palettizer.compress(dataloader=calibration_data, loss_fn=loss_fn)
L313:         return palettized_torch_model
```

## calibration-dataset-loader

`AneFactory/wa8a.py` lines 169-173 at commit `c10fd50` (file last modified by `9dfa439`, 2025-07-06)

```
L169:     def process_dataset_items(self, num_items=2):
L170:         """Process dataset items and save decoder inputs with labels and losses"""
L171:         # Load dataset
L172:         dataset = load_dataset("neuralmagic/LLM_compression_calibration", split="train")
L173:         
```

## perplexity-data-loading

`AneFactory/perplexity_evaluator.py` lines 30-46 at commit `c10fd50` (file last modified by `18633f4`, 2025-09-06)

```
L30:     def load_and_prepare_data(self, dataset_name, max_samples=50):
L31:         if dataset_name not in self.processors:
L32:             raise ValueError(f"Unsupported dataset: {dataset_name}")
L33:             
L34:         if dataset_name == "openai/gsm8k":
L35:             dataset = load_dataset(dataset_name, name="main", split="train")
L36:         else:
L37:             dataset = load_dataset(dataset_name, split="train")
L38:         conversations = []
L39:         for item in dataset:
L40:             if len(conversations) >= max_samples:
L41:                 break
L42:             processed = self.processors[dataset_name](item)
L43:             if processed:
L44:                 processed.append({"role": "user", "content": ""})
L45:                 conversations.append(processed)
L46:         return conversations
```

## perplexity-swift-logits

`AneFactory/perplexity_evaluator.py` lines 109-115 at commit `c10fd50` (file last modified by `18633f4`, 2025-09-06)

```
L109:     def _read_swift_logits(self, filepath='swiftLogitsTensor.json'):
L110:         with open(filepath, 'r') as f:
L111:             data = json.load(f)
L112:         tensor = torch.tensor(data['data'], dtype=torch.float32).reshape(data['shape'])
L113:         tensor = tensor[..., :-1, :].contiguous()
L114:         tensor = tensor[:, :-13, :]
L115:         return tensor
```

## perplexity-evaluate

`AneFactory/perplexity_evaluator.py` lines 137-172 at commit `c10fd50` (file last modified by `18633f4`, 2025-09-06)

```
L137:     def _calculate_perplexity(self, logits, labels):
L138:         if logits is None or labels is None:
L139:             return float('inf')
L140:         loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
L141:         return torch.exp(loss).item()
L142: 
L143:     def evaluate(self, dataset_name, max_samples=50):
L144:         conversations = self.data_processor.load_and_prepare_data(dataset_name, max_samples)
L145:         modes = self.modes
L146:         results = {mode: [] for mode in modes}
L147:         results['conversation_lengths'] = []
L148:         
L149:         for convo in tqdm(conversations, desc=f"Evaluating on {dataset_name}"):
L150:             full_tokens = self.tokenizer.apply_chat_template(convo, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
L151:             if full_tokens.shape[1] > self.max_length:
L152:                 continue
L153:             
L154:             results['conversation_lengths'].append(len(full_tokens))
L155:             token_ids = full_tokens[:, :-13]
L156:             labels = token_ids[:, 1:]
L157:             
L158:             for mode in modes:
L159:                 provider = self.providers[mode]
L160:                 if mode == 'swift':
L161:                     logits = provider.get_logits(convo)
L162:                 else:
L163:                     logits = provider.get_logits(token_ids)
L164:                 
L165:                 assert logits.shape[1] == labels.shape[1], f"Shape mismatch in {mode} mode. {logits.shape[1]}, {labels.shape[1]}"
L166:                 
L167:                 ppl = self._calculate_perplexity(logits, labels)
L168:                 results[mode].append(ppl)
L169: 
L170: 
L171:         results['total_conversations'] = len(results[modes[0]]) if modes else 0
L172:         return results
```

## vstimer-current

`VectorSpace/Sources/VectorSpace/VSTimer.swift` lines 29-50 at commit `129f7ba` (file last modified by `3cd7a1e`, 2025-11-10)

```
L29:     public var secondsToSecondToken: Double? {
L30:         guard let first = extTokenTimes.first else { return nil }
L31:         return first - responseRequestedTime
L32:     }
L33:     public var averageExtSeconds: Double? {
L34:         guard extTokenTimes.count > 1 else { return nil }
L35:         if extTokenTimes.count <= 13 {
L36:             // 少于或等于 13 个时，保持原逻辑
L37:             guard let last = extTokenTimes.last else { return nil }
L38:             return (last - extTokenTimes.first!) / Double(extTokenTimes.count - 1)
L39:         } else {
L40:             // 多于 13 个时，从第 11 个开始计算
L41:             let trimmed = Array(extTokenTimes.dropFirst(10))
L42:             guard let last = trimmed.last else { return nil }
L43:             return (last - trimmed.first!) / Double(trimmed.count - 1)
L44:         }
L45:     }
L46: 
L47:     public var tokensPerSecond: Double? {
L48:         guard let averageExtSeconds = averageExtSeconds else { return nil }
L49:         return 1/averageExtSeconds
L50:     }
```

## vstimer-before-2025-11-10

`VectorSpace/Sources/VectorSpace/VSTimer.swift` lines 29-40 at commit `b712fad` (file last modified by `b712fad`, 2025-08-20)

```
L29:     public var secondsToSecondToken: Double? {
L30:         guard let first = extTokenTimes.first else { return nil }
L31:         return first - responseRequestedTime
L32:     }
L33:     public var averageExtSeconds: Double? {
L34:         guard let last = extTokenTimes.last else { return nil }
L35:         return (last - extTokenTimes.first!)/Double(extTokenTimes.count-1)
L36:     }
L37:     public var tokensPerSecond: Double? {
L38:         guard let averageExtSeconds = averageExtSeconds else { return nil }
L39:         return 1/averageExtSeconds
L40:     }
```

## timer-at-2025-07-30

`VectorSpace/Sources/VectorSpace/Timer.swift` lines 29-40 at commit `3567ea9` (file last modified by `e5804ca`, 2025-05-04)

```
L29:     public var secondsToSecondToken: Double? {
L30:         guard let first = extTokenTimes.first else { return nil }
L31:         return first - responseRequestedTime
L32:     }
L33:     public var averageExtSeconds: Double? {
L34:         guard let last = extTokenTimes.last else { return nil }
L35:         return (last - extTokenTimes.first!)/Double(extTokenTimes.count-1)
L36:     }
L37:     public var tokensPerSecond: Double? {
L38:         guard let averageExtSeconds = averageExtSeconds else { return nil }
L39:         return 1/averageExtSeconds
L40:     }
```

## package-test-print-at-2025-07-30

`VectorSpace/Tests/VectorSpaceTests/VectorSpaceTests.swift` lines 7-41 at commit `3567ea9` (file last modified by `ac7db82`, 2025-07-28)

```
L7: @available(macOS 15.0, iOS 18.0, *)
L8: func requestResponse(from model: VSLanguageModel, userPrompt: String) async throws {
L9:     let messages: [VSMessage] = [
L10:         .init(role: .user, content: userPrompt)
L11:     ]
L12:     var config = VSResponseConfig()
L13: //    config.maxNewTokens = 1500
L14:     config.slidingContextWindow = true
L15:     config.enableThinking = false
L16: //    config.samplingStrategy = .temperature(0.7)
L17:     print("start model.respond")
L18:     let wordStream = try await model.respond(toMessages: messages, config: config)
L19:     do {
L20:         for try await word in wordStream {
L21:             print(word)
L22:         }
L23:     } catch {
L24:         print("Abnormal end in word generation.", error)
L25:     }
L26:     print("\nStream done. secondsToSecondToken", model.timer.secondsToSecondToken, "TokenPersecond", model.timer.tokensPerSecond)
L27: }
L28: 
L29: @available(macOS 15.0, iOS 18.0, *)
L30: @Test func modelTest() async throws {
L31: //    let path = "[elided: absolute local path]/voila.qwen3-0d6B.20250628-p6"
L32:     let path = "[elided: absolute local path]/qwen3test"
L33:     let fileURL = URL(fileURLWithPath: path)
L34:     let model = try await VSLanguageModel.fromDirectory(fileURL, meta: VSModelMeta.new)
L35:     for try await progress in model.loadModel() {
L36:         print("current progress: \(progress)")
L37:     }
L38:     try await Task.sleep(for: .seconds(2))
L39:     try await requestResponse(from: model, userPrompt: Prompts.france)
L40: //    try await requestResponse(from: model, userPrompt: "What can you help me with?")
L41: }
```

## package-test-meta-at-2025-07-29

`VectorSpace/Tests/VectorSpaceTests/extensions.swift` lines 12-14 at commit `528ad69` (file last modified by `528ad69`, 2025-07-29)

```
L12:     static let qwen06B = VSModelMeta(contextWindows: [64, 1024, 4000, 8000], decoderCount: 4, numHiddenLayers: 28, cacheSize: 1024, architecture: .qwen3)
L13:     static let new = VSModelMeta(contextWindows: [4001], decoderCount: 1, numHiddenLayers: 28, cacheSize: 1024, architecture: .qwen3, separatedPrefillExt: true)
L14:     static let qwen4B = VSModelMeta(contextWindows: [2048], decoderCount: 6, numHiddenLayers: 36, cacheSize: 1024, architecture: .qwen3, separatedPrefillExt: true)
```

## package-test-meta-at-2025-07-28

`VectorSpace/Tests/VectorSpaceTests/extensions.swift` lines 12-14 at commit `ac7db82` (file last modified by `ac7db82`, 2025-07-28)

```
L12:     static let qwen06B = VSModelMeta(contextWindows: [64, 1024, 4000, 8000], decoderCount: 4, numHiddenLayers: 28, cacheSize: 1024, architecture: .qwen3)
L13:     static let new = VSModelMeta(contextWindows: [128], decoderCount: 1, numHiddenLayers: 28, cacheSize: 1024, architecture: .qwen3, separatedPrefillExt: true)
L14:     static let qwen4B = VSModelMeta(contextWindows: [2048], decoderCount: 6, numHiddenLayers: 36, cacheSize: 1024, architecture: .qwen3, separatedPrefillExt: true)
```

## load-error-minus-14

`VectorSpace/Sources/VectorSpace/ModelLoader.swift` lines 301-312 at commit `129f7ba` (file last modified by `cc378e6`, 2025-09-09)

```
L301:     func checkIsCompilationError14(error: NSError) -> Bool {
L302:         guard error.domain == "com.apple.CoreML" else {
L303:             return false
L304:         }
L305:         if error.description.contains("error code: -14") {
L306:             return true
L307:         }
L308:         if error.description.contains("Couldn’t communicate with a helper application. (11)") {
L309:             return true
L310:         }
L311:         return false
L312:     }
```

## tester-timing-ms

`VSModelTester/test/MLModelViewModel.swift` lines 228-252 at commit `495627e` (file last modified by `495627e`, 2026-08-29)

```
L228:         do {
L229:             let inputs = createInputs(option: selectedOption)
L230:             let state = singleModel[0].makeState()
L231:             
L232:             // Run single warmup prediction
L233:             let firstStartTime = CFAbsoluteTimeGetCurrent()
L234:             print(inputs)
L235:             try await singleModel[0].prediction(from: inputs, using: state)
L236:             let firstPredictionTime = (CFAbsoluteTimeGetCurrent() - firstStartTime) * 1000
L237:             
L238:             var inOut = inputs
L239:             let consecutiveStartTime = CFAbsoluteTimeGetCurrent()
L240:             for _ in 0..<50 {
L241:                 let x = try await modelsPrediction(from: inOut, using: state)
L242: //                inOut["x"] = x
L243:             }
L244:             let consecutiveTotalTime = (CFAbsoluteTimeGetCurrent() - consecutiveStartTime) * 1000
L245:             let averagePredictionTime = consecutiveTotalTime / 50
L246:             
L247:             lastPredictionResult = PredictionResult(
L248:                 firstPredictionTime: firstPredictionTime,
L249:                 averagePredictionTime: averagePredictionTime,
L250:             )
L251:             
L252:         } catch {
```

## tester-timing-label

`VSModelTester/test/SingleModelView.swift` lines 84-88 at commit `495627e` (file last modified by `9ef55fc`, 2025-08-06)

```
L84:                                 .font(.headline)
L85:                             Text("First prediction: \(String(format: "%.2f", lastResult.firstPredictionTime))ms")
L86:                                 .foregroundColor(.blue)
L87:                             Text("Average time (20 runs): \(String(format: "%.2f", lastResult.averagePredictionTime))ms")
L88:                                 .foregroundColor(.blue)
```

## tester-pressure-load

`VSModelTester/test/MLModelViewModel.swift` lines 93-160 at commit `495627e` (file last modified by `495627e`, 2026-08-29)

```
L93:     func loadModelsIntoMemory() async {
L94:         let loadCount = await MainActor.run { modelCountToLoad }
L95:         
L96:         await MainActor.run {
L97:             error = nil
L98:             models.removeAll()
L99:             modelDescription = nil
L100:             statusMessage = "Starting to load \(loadCount) models into memory...\n"
L101:         }
L102:         
L103:         let loadedModels = await Task.detached { [weak self] in
L104:             guard let self = self else { return [MLModel]() }
L105:             var newModels: [MLModel] = []
L106:             
L107:             do {
L108:                 for i in 0..<loadCount {
L109:                     await MainActor.run {
L110:                         self.statusMessage += "Loading model \(i) into memory...\n"
L111:                     }
L112:                     
L113:                     let decoderName = "decoder\(i)"
L114:                     guard let modelURL = Bundle.main.url(forResource: decoderName, withExtension: "mlmodelc") else {
L115:                         await MainActor.run {
L116:                             self.statusMessage += "Model \(decoderName) not found in bundle\n"
L117:                         }
L118:                         continue
L119:                     }
L120:                     let config = MLModelConfiguration()
L121:                     config.computeUnits = .cpuAndNeuralEngine
L122:                     var optimizationHints = MLOptimizationHints()
L123:                     optimizationHints.reshapeFrequency = .frequent
L124:                     config.optimizationHints = optimizationHints
L125:                     let loadedModel = try MLModel(contentsOf: modelURL, configuration: config)
L126:                     newModels.append(loadedModel)
L127:                     states.append(loadedModel.makeState())
L128:                     let pointer = Unmanaged.passUnretained(loadedModel).toOpaque()
L129:                     let size = malloc_size(pointer)
L130:                     print("Heap allocation size: \(size) bytes")
L131:                     
L132:                     await MainActor.run {
L133:                         self.statusMessage += "Loaded model \(i) into memory\n"
L134:                     }
L135:                 }
L136:                 
L137:                 await MainActor.run {
L138:                     self.statusMessage += "Finished loading \(newModels.count) models into memory\n"
L139:                 }
L140:                 
L141:                 return newModels
L142:             } catch {
L143:                 await MainActor.run {
L144:                     self.error = "Failed to load models into memory: \(error.localizedDescription)"
L145:                     self.statusMessage += "Error: \(error.localizedDescription)\n"
L146:                 }
L147:                 return []
L148:             }
L149:         }.value
L150:         
L151:         await MainActor.run {
L152:             models = loadedModels
L153:             
L154:             if let firstModel = models.first {
L155:                 modelDescription = firstModel.modelDescription.description
L156:             }
L157:             
L158:             modelCount = models.count
L159:         }
L160:     }
```

## tester-pressure-stepper

`VSModelTester/test/PressureTestView.swift` lines 35-41 at commit `495627e` (file last modified by `f476ba1`, 2025-07-20)

```
L35:             VStack(spacing: 12) {
L36:                 HStack {
L37:                     Text("Models to load: \(viewModel.modelCountToLoad)")
L38:                         .font(.subheadline)
L39:                     Spacer()
L40:                     Stepper("", value: $viewModel.modelCountToLoad, in: 1...30)
L41:                         .labelsHidden()
```

## pinned-coremltools-version

`vscoreml/requirements.txt` lines 19-19 at commit `2422c1c` (file last modified by `a2bb8ce`, 2025-07-05)

```
L19: coremltools==8.3.0
```

## perplexity-evaluate-at-2025-08-30

`AneFactory/perplexity_evaluator.py` lines 221-260 at commit `8b35081` (file last modified by `19ecc53`, 2025-08-30)

```
L221:     def evaluate_conversations(self, conversations):
L222:         """Evaluate perplexity on a list of conversations and return results"""
L223:         python_full_perplexities = []
L224:         swift_full_perplexities = []
L225:         conversation_lengths = []
L226:         processed_conversations = 0
L227:         
L228:         for i, conversation in enumerate(tqdm(conversations, desc="Evaluating conversations")):
L229:             try:
L230:                 # Use process_message_with_template to get token IDs
L231:                 conversation.append({
L232:                     "role": "user",
L233:                     "content": ""
L234:                 }
L235:                 )
L236:                 token_ids = self.data_processor.process_message_with_template(
L237:                     conversation, 
L238:                     self.perplexity_calculator.tokenizer,
L239:                     skip_if_too_long=True
L240:                 )
L241:                 self.data_processor.save_message_swift_json(conversation)
L242:                 self.run_swift_test()
L243:                 swift_logit_tensor = self.read_json_swift_result()
L244:                 print("swift size:",swift_logit_tensor.shape)
L245:                 # Skip if message was too long
L246:                 if token_ids is None:
L247:                     continue
L248:                 
L249:                 conversation_lengths.append(len(token_ids))
L250:                 # Calculate perplexity from token IDs
L251:                 python_full_ppl, labels = self.perplexity_calculator.calculate_perplexity_from_tokens(token_ids)
L252:                 swift_ppl = self.perplexity_calculator.calculate_perplexity_from_logits(swift_logit_tensor, labels)
L253:                 assert(labels.shape[1] == swift_logit_tensor.shape[1])
L254:                 python_full_perplexities.append(python_full_ppl)
L255:                 swift_full_perplexities.append(swift_ppl)
L256:                 processed_conversations += 1
L257:                 
L258:             except Exception as e:
L259:                 print(f"Error processing conversation {i}: {e}")
L260:                 continue
```

## perplexity-swift-timeout-at-2025-08-30

`AneFactory/perplexity_evaluator.py` lines 275-300 at commit `8b35081` (file last modified by `19ecc53`, 2025-08-30)

```
L275:     def run_swift_test(self):
L276:         """Change to VectorSpace directory and run Swift test"""
L277:         import subprocess
L278:         
L279:         try:
L280:             # Change to the VectorSpace directory and run the test
L281:             result = subprocess.run(
L282:                 ['swift', 'test', '--filter', 'jsonMessageTest'],
L283:                 cwd='[elided: absolute local path]/VectorSpace',
L284:                 capture_output=True,
L285:                 text=True,
L286:                 timeout=60
L287:             )
L288:             print(f"Swift test exit code: {result.returncode}")
L289:             print(f"STDOUT:\n{result.stdout}")
L290:             if result.stderr:
L291:                 print(f"STDERR:\n{result.stderr}")
L292:             
L293:             return result.returncode == 0
L294:             
L295:         except subprocess.TimeoutExpired:
L296:             print("Swift test timed out after 60 seconds")
L297:             return False
L298:         except Exception as e:
L299:             print(f"Error running Swift test: {e}")
L300:             return False
```

## package-test-meta-at-2025-08-26

`VectorSpace/Tests/VectorSpaceTests/extensions.swift` lines 12-12 at commit `7410260` (file last modified by `7410260`, 2025-08-26)

```
L12:     static let qwen06B = VSModelMeta(contextWindows: [64, 300, 2000], decoderCount: 1, numHiddenLayers: 36, cacheSize: 1024, architecture: .qwen3, integratedHead: true)
```
