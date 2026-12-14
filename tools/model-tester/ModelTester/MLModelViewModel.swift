import SwiftUI
import CoreML

class MLModelViewModel: ObservableObject {
    @Published var isLoading = false
    @Published var isRunning = false
    @Published var error: String?
    @Published var modelDescription: String?
    @Published var selectedOption = 1
    @Published var lastPredictionResult: PredictionResult?
    @Published var modelCount = 0
    @Published var modelCountToLoad = 5
    @Published var predictionCount = 5
    @Published var statusMessage = ""
    var states: [MLState] = []
    var singleModel: [MLModel] = []
    var models: [MLModel] = []
    var cacheUpdateModel: MLModel?
    
    func loadSingleModel() async {
        isLoading = true
        error = nil
        singleModel.removeAll()
        modelDescription = nil
        
        let modelURL = Bundle.main.url(forResource: "cache", withExtension: "mlmodelc")!
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let model = try! MLModel(contentsOf: modelURL, configuration: config)
        singleModel.append(model)
        let state = model.makeState()
        
//        let cacheUpdateURL = Bundle.main.url(forResource: "cacheUpdate", withExtension: "mlmodelc")!
//        let updateConfig = MLModelConfiguration()
//        updateConfig.computeUnits = .cpuAndNeuralEngine
//        let cacheUpdateModelLoaded = try! MLModel(contentsOf: cacheUpdateURL, configuration: updateConfig)
//        cacheUpdateModel = cacheUpdateModelLoaded

        modelDescription = singleModel[0].modelDescription.description
        modelCount = 1
        isLoading = false
    }
    
    func compileAllModels() async {
        let compileModelCount = 5
        await MainActor.run {
            error = nil
            statusMessage = "Starting compilation of \(compileModelCount) models...\n"
        }
        
        await Task.detached { [weak self] in
            guard let self = self else { return }
            
            do {
                for i in 0..<compileModelCount {
                    await MainActor.run {
                        self.statusMessage += "Compiling model \(i)...\n"
                    }
                    
                    let decoderName = "decoder\(i)"
                    guard let modelURL = Bundle.main.url(forResource: decoderName, withExtension: "mlmodelc") else {
                        await MainActor.run {
                            self.statusMessage += "Model \(decoderName) not found in bundle\n"
                        }
                        continue
                    }
                    
                    let config = MLModelConfiguration()
                    config.computeUnits = .cpuAndNeuralEngine
                    var optimizationHints = MLOptimizationHints()
                    optimizationHints.reshapeFrequency = .frequent
                    config.optimizationHints = optimizationHints
                    _ = try MLModel(contentsOf: modelURL, configuration: config)
                    
                    await MainActor.run {
                        self.statusMessage += "Compiled model \(i)\n"
                    }
                }
                
                await MainActor.run {
                    self.statusMessage += "Finished compiling all models\n"
                }
            } catch {
                await MainActor.run {
                    self.error = "Failed to compile models: \(error.localizedDescription)"
                    self.statusMessage += "Error: \(error.localizedDescription)\n"
                }
            }
        }.value

    }
    
    func loadModelsIntoMemory() async {
        let loadCount = await MainActor.run { modelCountToLoad }
        
        await MainActor.run {
            error = nil
            models.removeAll()
            modelDescription = nil
            statusMessage = "Starting to load \(loadCount) models into memory...\n"
        }
        
        let loadedModels = await Task.detached { [weak self] in
            guard let self = self else { return [MLModel]() }
            var newModels: [MLModel] = []
            
            do {
                for i in 0..<loadCount {
                    await MainActor.run {
                        self.statusMessage += "Loading model \(i) into memory...\n"
                    }
                    
                    let decoderName = "decoder\(i)"
                    guard let modelURL = Bundle.main.url(forResource: decoderName, withExtension: "mlmodelc") else {
                        await MainActor.run {
                            self.statusMessage += "Model \(decoderName) not found in bundle\n"
                        }
                        continue
                    }
                    let config = MLModelConfiguration()
                    config.computeUnits = .cpuAndNeuralEngine
                    var optimizationHints = MLOptimizationHints()
                    optimizationHints.reshapeFrequency = .frequent
                    config.optimizationHints = optimizationHints
                    let loadedModel = try MLModel(contentsOf: modelURL, configuration: config)
                    newModels.append(loadedModel)
                    states.append(loadedModel.makeState())
                    let pointer = Unmanaged.passUnretained(loadedModel).toOpaque()
                    let size = malloc_size(pointer)
                    print("Heap allocation size: \(size) bytes")
                    
                    await MainActor.run {
                        self.statusMessage += "Loaded model \(i) into memory\n"
                    }
                }
                
                await MainActor.run {
                    self.statusMessage += "Finished loading \(newModels.count) models into memory\n"
                }
                
                return newModels
            } catch {
                await MainActor.run {
                    self.error = "Failed to load models into memory: \(error.localizedDescription)"
                    self.statusMessage += "Error: \(error.localizedDescription)\n"
                }
                return []
            }
        }.value
        
        await MainActor.run {
            models = loadedModels
            
            if let firstModel = models.first {
                modelDescription = firstModel.modelDescription.description
            }
            
            modelCount = models.count
        }
    }
    
    func releaseAllModels() {
        models.removeAll()
        modelDescription = nil
        modelCount = 0
        statusMessage = "Released all models from memory\n"
    }
    
    func runPrediction() async {
        
        // Test function to verify MLState update with cache output
        func testStateUpdate(state: MLState, cacheOutput: MLTensor) async -> Bool {
            let cacheOutputArray = await cacheOutput.shapedArray(of: Float16.self)
            let positionValue = 1 // The position we're checking
            var updateMatches = true
            
            state.withMultiArray(for: "kvCache") { stateMultiArray in
                // Check if the values at position i=1 match the cache output values
                var arrayIndex = 0
                for batch in 0..<stateMultiArray.shape[0].intValue {
                    for head in 0..<stateMultiArray.shape[1].intValue {
                        for feature in 0..<stateMultiArray.shape[3].intValue {
                            for dim in 0..<stateMultiArray.shape[4].intValue {
                                let index = [batch, head, positionValue, feature, dim].map { NSNumber(value: $0) }
                                let stateValue = Float16(stateMultiArray[index].floatValue)
                                
                                // Compare with corresponding value from cache output
                                if arrayIndex < cacheOutputArray.scalars.count {
                                    let cacheOutputValue = cacheOutputArray.scalars[arrayIndex]
                                    if abs(stateValue - cacheOutputValue) > 1e-3 {
                                        updateMatches = false
                                        fatalError()
                                    }
                                }
                                arrayIndex += 1
                            }
                        }
                    }
                }
            }
            
            print("State update test:")
            print("- Cache output values count: \(cacheOutputArray.scalars.count)")
            print("- State update matches cache output: \(updateMatches)")
            
            return updateMatches
        }

        func modelsPrediction(from inputs: [String: MLTensor], using state: MLState) async throws{
            let firstRes = try await singleModel[0].prediction(from: inputs, using: state)
            
            // Get var_7002 output to use as new_kv for cacheUpdate model
            if let var_7002 = firstRes["var_7002"], let cacheUpdateModel = cacheUpdateModel {
                let position = MLTensor(repeating: 1, shape: [1], scalarType: Int32.self)
                
                let cacheUpdateInputs: [String: MLTensor] = [
                    "new_kv": var_7002,
                    "position": position
                ]
                let _ = try await cacheUpdateModel.prediction(from: cacheUpdateInputs, using: state)
//                let updateSuccess = await testStateUpdate(state: state, cacheOutput: var_7002)
            }
        }
        
        isRunning = true
        error = nil
        
        do {
            let inputs = createInputs(option: selectedOption)
            let state = singleModel[0].makeState()
            
            // Run single warmup prediction
            let firstStartTime = CFAbsoluteTimeGetCurrent()
            print(inputs)
            try await singleModel[0].prediction(from: inputs, using: state)
            let firstPredictionTime = (CFAbsoluteTimeGetCurrent() - firstStartTime) * 1000
            
            var inOut = inputs
            let consecutiveStartTime = CFAbsoluteTimeGetCurrent()
            for _ in 0..<50 {
                let x = try await modelsPrediction(from: inOut, using: state)
//                inOut["x"] = x
            }
            let consecutiveTotalTime = (CFAbsoluteTimeGetCurrent() - consecutiveStartTime) * 1000
            let averagePredictionTime = consecutiveTotalTime / 50
            
            lastPredictionResult = PredictionResult(
                firstPredictionTime: firstPredictionTime,
                averagePredictionTime: averagePredictionTime,
            )
            
        } catch {
            self.error = "Prediction failed: \(error.localizedDescription)"
        }
        
        isRunning = false
    }
    
    private func createInputs(option: Int) -> [String: MLTensor] {
        let hiddenSize=1024
        let sSq = 64
        let lSq = 4000
        if option == 0 {
            let x = MLTensor(randomUniform: [1, sSq, hiddenSize], scalarType: Float16.self)
            let mask = MLTensor(zeros: [1, 1, sSq, sSq+1], scalarType: Float16.self)
            let posId = MLTensor(randomUniform: [sSq,1], scalarType: Float16.self)
            
            return [
                "x": x,
                "mask": mask,
                "posIds": posId
            ]
        } else if option == 1 {
            let x = MLTensor(randomUniform: [1, 1, hiddenSize], scalarType: Float16.self)
            let mask = MLTensor(zeros: [1, 1, 1, sSq], scalarType: Float16.self)
            let posId = MLTensor(randomUniform: [1,1], scalarType: Float16.self)
            
            return [
                "x": x,
                "mask": mask,
                "posIds": posId
            ]
        } else if option == 2 {
            let x = MLTensor(randomUniform: [1, 2000, hiddenSize], scalarType: Float16.self)
            let mask = MLTensor(zeros: [1, 1, 2000, 2001], scalarType: Float16.self)
            let posId = MLTensor(randomUniform: [2000,1], scalarType: Float16.self)
            
            return [
                "x": x,
                "mask": mask,
                "posIds": posId
            ]
        } else {
            let x = MLTensor(randomUniform: [1, 1, hiddenSize+1], scalarType: Float16.self)
            let mask = MLTensor(zeros: [1, 1, 1, lSq], scalarType: Float16.self)
            let posId = MLTensor(randomUniform: [1,1+1], scalarType: Float16.self)
            
            return [
                "x": x,
//                "cos": cos,
//                "sin": cos,
                "mask": mask,
                "posIds": posId
            ]
        }
    }
}
